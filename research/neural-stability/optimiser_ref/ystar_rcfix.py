"""
YStar with RC1–RC3 repairs applied to the locked baseline (ystar.py).

Kept from ystar.py
  * γ = E/(E+θ) unbounded in E
  * (1−γ) gates ALL directions  (ablation: load-bearing)
  * momentum + bias-corrected first moment
  * rolling metric (not a frozen μ₀)

Changed
  RC1  predict μ̂,var̂ from F_{t−1}, compute E/g_X, THEN Huber-update.
       Current X cannot contaminate the reference used to judge it.
  RC2  projection uses angular agreement of whitened F and g_X;
       magnitudes are never forced into one scalar subtraction.
  RC3  bias-corrected EMA + N_eff.  No 120-step warmup.  While
       N_eff is small, γ is suppressed (controller inactive) instead
       of running SGD at 0.02·lr for 120 steps.

    from ystar_rcfix import YStarRC
    opt = YStarRC(model.parameters(), lr=0.2)
    opt.zero_grad(); loss.backward(); opt.step()
"""
from __future__ import annotations

from typing import List, Optional

import torch

from geo_controller import RobustReference, _angular_discrepancy

__all__ = ["YStarRC"]


class YStarRC:
    def __init__(
        self,
        params,
        lr: float = 0.2,
        u_rate: float = 0.1,
        beta1: float = 0.9,
        roll_rho: float = 0.99,
        huber_c: float = 2.5,
        n0: float = 10.0,
        deadzone: float = 0.05,
        theta: float = 1.0,
        eps: float = 1e-8,
    ):
        self.params: List[torch.nn.Parameter] = [p for p in params if p.requires_grad]
        self.lr = float(lr)
        self.u_rate = float(u_rate)
        self.beta1 = float(beta1)
        self.n0 = float(n0)
        self.deadzone = float(deadzone)
        self.theta = float(theta)
        self.eps = float(eps)
        self.ref = RobustReference(rho=roll_rho, huber_c=huber_c, eps=eps)
        self._g = 0.0
        self._v1: Optional[torch.Tensor] = None
        self.step_n = 0
        self.u = 1.0
        self.D_dir = 0.0
        self.gnorm = 0.0

    def _flat(self) -> torch.Tensor:
        return torch.cat([p.data.reshape(-1) for p in self.params]).cpu().float()

    def _flat_grad(self) -> torch.Tensor:
        return torch.cat([
            p.grad.data.reshape(-1).cpu().float() if p.grad is not None
            else torch.zeros(p.numel())
            for p in self.params
        ])

    def _apply(self, delta: torch.Tensor):
        i = 0
        for p in self.params:
            n = p.numel()
            p.data.add_(delta[i:i + n].reshape(p.shape).to(p.device))
            i += n

    def zero_grad(self, set_to_none: bool = False):
        for p in self.params:
            if p.grad is not None:
                if set_to_none:
                    p.grad = None
                else:
                    p.grad.zero_()

    def step(self):
        X = self._flat()
        F = -self._flat_grad()
        self.gnorm = float(F.norm())
        if self._v1 is None:
            self._v1 = torch.zeros(len(X))

        mu_hat, var_hat, N_eff = self.ref.predict()
        if mu_hat is None:
            # first step: take the raw gradient, seed the reference, no brake
            self._apply(self.lr * F)
            self.ref.update(X)
            self.step_n += 1
            self.u = 1.0
            return

        # RC1: geometry from PREDICTED reference, not the updated one
        S = X - mu_hat
        gX = 2.0 * S / (var_hat + self.eps)
        E = float((S * S / (var_hat + self.eps)).sum())

        # RC2: dimensionless direction, not F − g_X
        inv_std = 1.0 / (var_hat.sqrt() + self.eps)
        self.D_dir = _angular_discrepancy(F * inv_std, gX * inv_std, self.eps)

        # RC3: suppress γ until N_eff is large enough
        conf = N_eff / (N_eff + self.n0)
        g_t = (E / (E + self.theta + self.eps)) * conf
        if self.D_dir < self.deadzone:
            g_t *= 0.0  # stable geometry → get out of the way
        dg = g_t - self._g
        if dg < 0:
            dg = max(-self.u_rate, dg)
        self._g += dg
        g = self._g
        self.u = 1.0 - g

        gdir = gX / (float(gX.norm()) + self.eps)
        proj = float(torch.dot(F, gdir))
        Fe = (1.0 - g) * (F - g * max(proj, 0.0) * gdir)

        self._v1 = self.beta1 * self._v1 + (1.0 - self.beta1) * Fe
        t = self.step_n + 1
        delta = self.lr * (self._v1 / (1.0 - self.beta1 ** t))
        if torch.isfinite(delta).all():
            self._apply(delta)

        self.ref.update(X)
        self.step_n += 1

    @property
    def gamma(self) -> float:
        return self._g
