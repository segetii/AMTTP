"""
Predictive geometric friction — not gradient clipping.

Claim
-----
Instability is a *geometric* event: the current force F = −∇L disagrees
with the expected collapse direction g_X *before* ‖∇L‖ has exploded.
Friction γ ∈ [0, 1) is applied to the force, then the base optimiser
steps on the already-damped gradient.

    predict θ̂ from F_{t−1}
    observe (X, F)
    D, E  ←  lagged geometry          # detection, ahead of the update
    γ     ←  φ(D, E, N_eff)            # friction; 0 = idle
    F*    ←  (1 − γ) F                 # apply friction to the force
    base.step() on F*                  # Adam/SGD compete as the plant
    update reference                   # AFTER the decision (RC1)

This is the same object as BSDT / Y* / CanFull: adaptive friction from
a state signal.  It is not clip(‖g‖, τ).  Clipping waits for a large
norm and rescales it.  Here γ can rise while ‖g‖ is still moderate.

Usage
-----
    opt = GeoController(model.parameters(), base="adam", lr=1e-3)
    opt.zero_grad(); loss.backward(); opt.step()
    # opt.gamma  friction applied this step (0 = none)
    # opt.D_dir  angular discrepancy (ahead signal)
    # opt.gnorm  raw gradient norm (for lead-time plots)
"""
from __future__ import annotations

import math
from typing import Iterable, List, Optional

import torch

__all__ = ["GeoController", "RobustReference"]


class RobustReference:
    """Lagged, Huber-weighted, bias-corrected EMA of a vector.

    State at the start of step t is F_{t-1} only.  Call `predict()` to
    get (μ̂, σ̂², N_eff), then `update(x)` after the control decision.
    """

    def __init__(self, rho: float = 0.99, huber_c: float = 2.5, eps: float = 1e-8):
        self.rho = float(rho)
        self.huber_c = float(huber_c)
        self.eps = float(eps)
        self.t = 0
        self._m: Optional[torch.Tensor] = None   # raw EMA of x
        self._v: Optional[torch.Tensor] = None   # raw EMA of (x-μ)²

    def ready(self) -> bool:
        return self._m is not None

    @property
    def N_eff(self) -> float:
        if self.t <= 0:
            return 0.0
        r = self.rho
        return (1.0 - r ** self.t) / (1.0 - r)

    def predict(self):
        """Return bias-corrected (mu_hat, var_hat, N_eff) from F_{t-1}."""
        if self._m is None:
            return None, None, 0.0
        bc = 1.0 - self.rho ** self.t
        mu = self._m / max(bc, self.eps)
        var = (self._v / max(bc, self.eps)).clamp(min=self.eps)
        return mu, var, self.N_eff

    def update(self, x: torch.Tensor):
        """Huber-weighted EMA *after* the anomaly decision."""
        if self._m is None:
            self._m = x.clone()
            self._v = torch.ones_like(x) * float(x.var().clamp(min=self.eps))
            self.t = 1
            return
        mu_hat, var_hat, _ = self.predict()
        z = (x - mu_hat) / (var_hat.sqrt() + self.eps)
        w = torch.clamp(self.huber_c / (z.abs() + self.eps), max=1.0)
        alpha = 1.0 - self.rho
        self._m = (1.0 - alpha * w) * self._m + (alpha * w) * x
        d = x - mu_hat
        self._v = (1.0 - alpha * w) * self._v + (alpha * w) * (d * d)
        self.t += 1


def _angular_discrepancy(a: torch.Tensor, b: torch.Tensor, eps: float) -> float:
    na = float(a.norm()) + eps
    nb = float(b.norm()) + eps
    cos = float(torch.dot(a, b)) / (na * nb)
    cos = max(-1.0, min(1.0, cos))
    return 1.0 - cos  # 0 aligned, 2 opposite


class GeoController:
    """Detect geometric discrepancy, apply friction to F, then step the plant."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        base: str = "adam",
        lr: float = 1e-3,
        rho: float = 0.99,
        huber_c: float = 2.5,
        k_dir: float = 4.0,
        k_mag: float = 0.5,
        deadzone: float = 0.05,
        n0: float = 10.0,
        momentum: float = 0.9,
        weight_decay: float = 0.0,
        eps: float = 1e-8,
    ):
        self.params: List[torch.nn.Parameter] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.k_dir = float(k_dir)
        self.k_mag = float(k_mag)
        self.deadzone = float(deadzone)
        self.n0 = float(n0)
        self.eps = float(eps)
        self.ref = RobustReference(rho=rho, huber_c=huber_c, eps=eps)
        self.step_n = 0
        self.u = 1.0          # remaining force fraction = 1 − γ
        self.gamma = 0.0      # friction applied to F this step
        self.D_dir = 0.0
        self.D_mag = 0.0
        self.N_eff = 0.0
        self.gnorm = 0.0      # raw ‖∇L‖ before friction (lead-time plot)
        self.history = {
            "u": [], "gamma": [], "D_dir": [], "D_mag": [],
            "N_eff": [], "gnorm": [],
        }

        P = self.params
        b = base.lower()
        if b == "sgd":
            self.base = torch.optim.SGD(P, lr=lr, momentum=momentum)
        elif b == "adamw":
            self.base = torch.optim.AdamW(P, lr=lr, weight_decay=weight_decay)
        elif b == "adam":
            self.base = torch.optim.Adam(P, lr=lr)
        else:
            raise ValueError(f"unknown base optimiser: {base}")

    # ── plumbing ──────────────────────────────────────────────
    def _flat(self) -> torch.Tensor:
        return torch.cat([p.data.reshape(-1) for p in self.params]).detach().float().cpu()

    def _flat_grad(self) -> torch.Tensor:
        parts = []
        for p in self.params:
            if p.grad is None:
                parts.append(torch.zeros(p.numel()))
            else:
                parts.append(p.grad.detach().reshape(-1).float().cpu())
        return torch.cat(parts)

    def zero_grad(self, set_to_none: bool = False):
        self.base.zero_grad(set_to_none=set_to_none)

    # ── control law ───────────────────────────────────────────
    def _friction(self, D_dir: float, D_mag: float, N_eff: float) -> float:
        """γ → 0 when stable or uncertain; γ ↑ when confident disagreement.

        Not clip(‖g‖): independent of raw gradient magnitude.
        """
        conf = N_eff / (N_eff + self.n0)
        d = max(0.0, D_dir - self.deadzone)
        D = conf * (d + self.k_mag * abs(D_mag) * (d > 0))
        u = 1.0 / (1.0 + self.k_dir * D)
        return float(1.0 - u)

    def _scale_grads(self, scale: float):
        s = float(scale)
        for p in self.params:
            if p.grad is not None:
                p.grad.mul_(s)

    def step(self):
        X = self._flat()
        F = -self._flat_grad()
        self.gnorm = float(F.norm())

        mu_hat, var_hat, N_eff = self.ref.predict()
        self.N_eff = N_eff

        if mu_hat is None:
            self.gamma = 0.0
            self.u = 1.0
            self.D_dir = 0.0
            self.D_mag = 0.0
            self.base.step()
            self.ref.update(X)
            self.step_n += 1
            self._log()
            return

        # Detection AHEAD of the parameter update (lagged reference only).
        inv_std = 1.0 / (var_hat.sqrt() + self.eps)
        S = X - mu_hat
        gX = 2.0 * S / (var_hat + self.eps)
        F_til = F * inv_std
        g_til = gX * inv_std
        self.D_dir = _angular_discrepancy(F_til, g_til, self.eps)
        nF = float(F_til.norm()) + self.eps
        nG = float(g_til.norm()) + self.eps
        self.D_mag = math.log(nF / nG)

        self.gamma = self._friction(self.D_dir, self.D_mag, N_eff)
        self.u = 1.0 - self.gamma

        # Friction on the force, then the competitor (Adam/SGD) steps.
        self._scale_grads(self.u)
        self.base.step()

        self.ref.update(X)
        self.step_n += 1
        self._log()

    def _log(self):
        self.history["u"].append(self.u)
        self.history["gamma"].append(self.gamma)
        self.history["D_dir"].append(self.D_dir)
        self.history["D_mag"].append(self.D_mag)
        self.history["N_eff"].append(self.N_eff)
        self.history["gnorm"].append(self.gnorm)
