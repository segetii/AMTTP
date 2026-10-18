"""
Differential Implicit Y*: low-rank implicit filter from free secants.

Upload these six files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_production_colab.py
    run_ystar_secant_production_colab.py
    run_ystar_implicit_colab.py

Then run:

    !python run_ystar_implicit_colab.py

A whole-block C* cap slows every direction in a tensor because one of them is
sharp. The exact linear integral on the learned subspace is the exponential
integrator, not implicit Euler:

    A ≈ U T U^T                         from 4 transformed secant pairs
    Delta x = -phi1(lr A) (lr gtilde)
    phi1(z) = (1 - exp(-z)) / z

The sweep compares both 4-mode integrators:

    implicit_euler  right rectangle:  eta_eff = lr / (1 + lr lambda)
    implicit        exact phi1:       eta_eff = (1 - exp(-lr lambda)) / lambda

phi1 is strictly less damped than implicit Euler at finite lr*lambda, and both
are unconditionally stable on the learned subspace. C* remains only as an
emergency residual guard for curvature orthogonal to U. Extension VII
(hadaptive) still projects collapse-aligned motion after the filter.

Ordinary steps need no extra backward pass. One rotating exact probe every 64
steps calibrates the secant history, inherited from the multi-secant parent.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from run_ystar_family_colab import (
    DEVICE,
    EPOCHS,
    LRS,
    YStarFamily,
    failed,
    make_data,
    make_model,
)
from run_ystar_production_colab import (
    SEEDS8,
    YStarProduction,
    wilson,
)
from run_ystar_secant_production_colab import YStarSecantProduction
from run_ystar_vector_handover_colab import YStarVectorHandover


METHODS = (
    "Adam",
    "AdamW",
    "hadaptive",
    "secant_production",
    "implicit_euler",
    "implicit",
)

KINDS = ("linear", "mlp")


class YStarImplicit(YStarSecantProduction):
    """Raw adaptive plant with a low-rank curvature filter.

    integrator='phi1'  exact exponential integral (default, named 'implicit')
    integrator='euler' right-rectangle implicit Euler ('implicit_euler')
    """

    def __init__(
        self, params, lr=0.05, qr_floor=1e-8, integrator="phi1", **kwargs
    ):
        super().__init__(params, lr=lr, **kwargs)
        if integrator not in ("phi1", "euler"):
            raise ValueError("integrator must be 'phi1' or 'euler'")
        self.integrator = integrator
        self.qr_floor = float(qr_floor)
        self._secant_s_full = [[] for _ in self._blocks]
        self._secant_y_full = [[] for _ in self._blocks]
        self._residual_curv = torch.zeros(
            len(self._blocks),
            device=self.device,
            dtype=self.state_dtype,
        )
        self.implicit_rank = 0.0
        self.implicit_top = 0.0
        self.residual_curvature = 0.0
        self.filter_gain = 1.0

    def _append_history(self, block, s, y):
        super()._append_history(block, s, y)
        self._secant_s_full[block].append(
            s.detach().to(dtype=self.state_dtype)
        )
        self._secant_y_full[block].append(
            y.detach().to(dtype=self.state_dtype)
        )
        if len(self._secant_s_full[block]) > self.history_size:
            self._secant_s_full[block].pop(0)
            self._secant_y_full[block].pop(0)

    def _update_alpha(self):
        """Keep the raw Adam metric after calibration; implicit damping replaces alpha."""
        if not self._ready:
            self._alpha_b.fill_(1.0)
            self._criticality_b.fill_(1.0)
            return
        self._alpha_b.zero_()
        target, criticality = self._alpha_target()
        self._criticality_b = criticality
        _ = target

    def _block_subspace(self, block, metric):
        """Orthonormal basis U and PSD projected curvature T for one block."""
        if not self._secant_s_full[block]:
            return None
        sl = self._blocks[block]
        mh = metric[sl].clamp(1e-16, 1e16).sqrt()
        p_cols = []
        q_cols = []
        for displacement, response in zip(
            self._secant_s_full[block], self._secant_y_full[block]
        ):
            p = displacement / mh
            q = mh * response
            if float(p.norm()) <= 1e-10:
                continue
            p_cols.append(p)
            q_cols.append(q)
        if not p_cols:
            return None

        p_matrix = torch.stack(p_cols, dim=1).double()
        q_matrix = torch.stack(q_cols, dim=1).double()
        try:
            basis, triangular = torch.linalg.qr(p_matrix, mode="reduced")
            # pinv drops numerically dependent columns without invalid QR slicing.
            projected = q_matrix @ torch.linalg.pinv(triangular)
            t_matrix = basis.T @ projected
        except RuntimeError:
            return None
        rank = int(
            (triangular.diag().abs() > self.qr_floor * triangular.diag().abs().max().clamp_min(1e-12)).sum()
        )
        if rank == 0:
            return None
        t_matrix = 0.5 * (t_matrix + t_matrix.T)
        try:
            eigenvalues, eigenvectors = torch.linalg.eigh(t_matrix)
        except RuntimeError:
            return None
        eigenvalues = eigenvalues.clamp_min(0.0)
        return basis, eigenvalues, eigenvectors, mh.double()

    def _implicit_filter(self, force, metric):
        """Exponential / phi1 damping in the learned sharp subspace of each block."""
        ranks = []
        tops = []
        residuals = []
        raw_norm = force.norm().clamp_min(1e-16)
        filtered = force.clone()

        for block, sl in enumerate(self._blocks):
            subspace = self._block_subspace(block, metric)
            if subspace is None:
                ranks.append(0.0)
                self._residual_curv[block] = 0.0
                continue
            basis, eigenvalues, eigenvectors, mh = subspace
            ranks.append(float(basis.shape[1]))
            tops.append(
                float(eigenvalues.max()) if eigenvalues.numel() else 0.0
            )

            gtilde = (-filtered[sl].double() / mh.clamp_min(1e-16))
            coeff = basis.T @ gtilde
            rotated = eigenvectors.T @ coeff
            scale = self.lr * eigenvalues
            if self.integrator == "euler":
                # Right rectangle: eta_eff = lr / (1 + lr lambda)
                phi = 1.0 / (1.0 + scale).clamp_min(1e-12)
            else:
                # Exact integral of e^{-lambda t} over [0, lr].
                phi = torch.where(
                    scale < 1e-6,
                    1.0 - 0.5 * scale,
                    (1.0 - torch.exp(-scale)) / scale.clamp_min(1e-12),
                )
            coeff_exp = eigenvectors @ (phi * rotated)
            gtilde_safe = gtilde - basis @ (coeff - coeff_exp)
            filtered[sl] = (-mh * gtilde_safe).to(dtype=force.dtype)

            residual = 0.0
            for displacement, response in zip(
                self._secant_s_full[block], self._secant_y_full[block]
            ):
                p = (displacement.double() / mh)
                q = (response.double() * mh)
                p_norm = p.norm()
                if float(p_norm) <= 1e-10:
                    continue
                q_perp = q - basis @ (basis.T @ q)
                residual = max(residual, float(q_perp.norm() / p_norm))
            self._residual_curv[block] = residual
            residuals.append(residual)

        self.implicit_rank = float(np.mean(ranks)) if ranks else 0.0
        self.implicit_top = float(max(tops)) if tops else 0.0
        self.residual_curvature = float(max(residuals)) if residuals else 0.0
        self.filter_gain = float(filtered.norm() / raw_norm)
        return filtered

    def _adaptive_force(self, grad, t):
        force, metric = super()._adaptive_force(grad, t)
        if self._ready:
            force = self._implicit_filter(force, metric)
        return force, metric

    def _lr_cstar(self, lr, n):
        """Emergency residual cap only. Learned sharp modes are already implicit."""
        if not self._ready:
            return super()._lr_cstar(lr, n)

        lr_vec = torch.full(
            (n,), float(lr), device=self.device, dtype=self.state_dtype
        )
        boundary = 2.0 * self.c_safety * self.emergency_ratio
        capped_blocks = []
        for block, sl in enumerate(self._blocks):
            residual = float(self._residual_curv[block])
            cap = float(lr)
            if residual > 0.0:
                cap = min(cap, boundary / residual)
            lr_vec[sl] = cap
            capped_blocks.append(cap < float(lr) * (1.0 - 1e-7))
        self.cstar_cap_fraction = sum(capped_blocks) / max(
            len(capped_blocks), 1
        )
        self.cstar_cap_active = any(capped_blocks)
        return lr_vec


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name == "hadaptive":
        return YStarVectorHandover(params, lr=lr, mode="hadaptive")
    if name == "secant_production":
        return YStarSecantProduction(params, lr=lr)
    if name == "implicit_euler":
        return YStarImplicit(params, lr=lr, integrator="euler")
    if name == "implicit":
        return YStarImplicit(params, lr=lr, integrator="phi1")
    raise KeyError(name)


def _flat_params(model):
    return torch.cat(
        [parameter.detach().reshape(-1) for parameter in model.parameters()]
    ).clone()


def run(name, lr, seed, kind):
    torch.manual_seed(seed)
    x, y = make_data(seed)
    split = int(0.8 * len(x))
    train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x[:split], y[:split]),
        batch_size=128,
        shuffle=True,
        pin_memory=DEVICE.type == "cuda",
    )
    model = make_model(kind).to(DEVICE)
    optimizer = make_optimizer(name, model, lr)
    ystar = isinstance(optimizer, YStarFamily)
    production = isinstance(optimizer, YStarProduction)
    implicit = isinstance(optimizer, YStarImplicit)
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    controls = []
    active_blocks = []
    alphas = []
    caps = []
    ranks = []
    tops = []
    residuals = []
    gains = []
    ortherr = []

    for _ in range(EPOCHS):
        for xb, yb in train:
            xb = xb.to(DEVICE, non_blocking=True)
            yb = yb.to(DEVICE, non_blocking=True)
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            value = float(loss.detach())
            loss.backward()
            grads = [
                parameter.grad.detach().reshape(-1)
                for parameter in model.parameters()
                if parameter.grad is not None
            ]
            grad_norm = float(torch.cat(grads).norm()) if grads else 0.0
            if initial is None and math.isfinite(value):
                initial = value
            if failed(value, initial or value, grad_norm):
                return None

            if ystar:
                xb_b, yb_b = xb, yb
                optimizer.set_closure(
                    lambda: criterion(model(xb_b).squeeze(-1), yb_b)
                )

            before = _flat_params(model)
            optimizer.step()
            after = _flat_params(model)
            moved = float((after - before).norm())
            rel_steps.append(moved / max(float(before.norm()), 1e-12))

            if ystar:
                active_blocks.append(
                    float(getattr(optimizer, "block_active_fraction", 0.0))
                )
                u = getattr(optimizer, "u_vector", None)
                if u is not None:
                    controls.extend(u.detach().cpu().tolist())
                ortherr.append(float(optimizer.orthogonal_error))
            if production:
                alphas.append(float(optimizer.alpha_median))
                caps.append(float(optimizer.cstar_cap_fraction))
            if implicit:
                ranks.append(float(optimizer.implicit_rank))
                tops.append(float(optimizer.implicit_top))
                residuals.append(float(optimizer.residual_curvature))
                gains.append(float(optimizer.filter_gain))

    model.eval()
    with torch.no_grad():
        pred = model(x[split:].to(DEVICE)).squeeze(-1)
        target = y[split:].to(DEVICE)
        if not torch.isfinite(pred).all():
            return None
        loss = float(criterion(pred, target))
        r2 = 1.0 - float(((target - pred) ** 2).sum()) / max(
            float(((target - target.mean()) ** 2).sum()), 1e-12
        )

    return {
        "loss": loss,
        "r2": r2,
        "relstep": float(np.median(rel_steps)) if rel_steps else 0.0,
        "actblk": float(np.mean(active_blocks)) if active_blocks else 0.0,
        "u50": float(np.median(controls)) if controls else 0.0,
        "alpha": float(np.median(alphas)) if alphas else (
            1.0 if ystar else 0.0
        ),
        "capblk": float(np.mean(caps)) if caps else 0.0,
        "rank": float(np.median(ranks)) if ranks else 0.0,
        "imtop": float(np.median(tops)) if tops else 0.0,
        "resid": float(np.median(residuals)) if residuals else 0.0,
        "fgain": float(np.median(gains)) if gains else 1.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
    }


def summarise(results):
    good = [result for result in results if result is not None]
    total = len(results)
    survived = len(good)
    lo, hi = wilson(survived, total)
    if not good:
        return {
            "survived": survived,
            "total": total,
            "lo": lo,
            "hi": hi,
            "loss": None,
        }
    losses = [result["loss"] for result in good]
    keys = (
        "r2",
        "relstep",
        "actblk",
        "u50",
        "alpha",
        "capblk",
        "rank",
        "imtop",
        "resid",
        "fgain",
    )
    row = {
        "survived": survived,
        "total": total,
        "lo": lo,
        "hi": hi,
        "loss": float(np.median(losses)),
        "q1": float(np.percentile(losses, 25)),
        "q3": float(np.percentile(losses, 75)),
        "ortherr": float(np.max([result["ortherr"] for result in good])),
    }
    for key in keys:
        row[key] = float(np.median([result[key] for result in good]))
    return row


def print_row(method, row):
    survival = f"{row['survived']}/{row['total']}"
    interval = f"[{row['lo']:.2f},{row['hi']:.2f}]"
    if row["loss"] is None:
        print(
            f"{method:<18}{survival:>9}{interval:>14}{'fail':>11}"
            f"{'n/a':>9}{'n/a':>12}{'n/a':>8}{'n/a':>9}"
            f"{'n/a':>8}{'n/a':>10}{'n/a':>8}{'n/a':>13}",
            flush=True,
        )
        return
    print(
        f"{method:<18}{survival:>9}{interval:>14}{row['loss']:>11.4f}"
        f"{row['r2']:>9.4f}{row['relstep']:>12.3e}"
        f"{row['alpha']:>8.3f}{row['capblk']:>9.3f}"
        f"{row['rank']:>8.2f}{row['imtop']:>10.2f}"
        f"{row['fgain']:>8.3f}{row['ortherr']:>13.3e}",
        flush=True,
    )


def sweep(kind):
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 141}")
        print(
            f"{kind} | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS} | "
            "implicit_euler vs phi1, residual C*"
        )
        print(f"{'=' * 141}")
        print(
            f"{'method':<18}{'survive':>9}{'90% CI':>14}{'loss':>11}"
            f"{'R2':>9}{'relstep':>12}{'alpha':>8}{'capblk':>9}"
            f"{'rank':>8}{'imtop':>10}{'fgain':>8}{'ortherr':>13}"
        )
        for method in METHODS:
            row = summarise(
                [run(method, lr, seed, kind) for seed in SEEDS8]
            )
            table[(lr, method)] = row
            print_row(method, row)
    return table


def conclusion(table, kind):
    print(f"\n{'=' * 141}")
    print(f"{kind} | quality among settings with no observed failure (8/8)")
    print(f"{'=' * 141}")
    print(f"{'method':<18}{'best lr':>10}{'best loss':>12}{'clean lrs':>12}")
    for method in METHODS:
        clean = [
            (lr, table[(lr, method)]["loss"])
            for lr in LRS
            if table[(lr, method)]["loss"] is not None
            and table[(lr, method)]["survived"]
            == table[(lr, method)]["total"]
        ]
        if not clean:
            print(f"{method:<18}{'n/a':>10}{'none':>12}{0:>12}")
            continue
        lr, loss = min(clean, key=lambda item: item[1])
        print(f"{method:<18}{lr:>10g}{loss:>12.4f}{len(clean):>12}")

    print(f"\n{'=' * 141}")
    print(f"{kind} | implicit_euler vs implicit (phi1) diagnostics")
    print(f"{'=' * 141}")
    print(
        f"{'method':<18}{'lr':>7}{'survive':>10}{'loss':>11}{'alpha':>9}"
        f"{'capblk':>10}{'rank':>8}{'imtop':>10}"
        f"{'resid':>10}{'fgain':>8}"
    )
    for method in ("implicit_euler", "implicit"):
        for lr in LRS:
            row = table[(lr, method)]
            survival = f"{row['survived']}/{row['total']}"
            if row["loss"] is None:
                print(f"{method:<18}{lr:>7g}{survival:>10}{'fail':>11}")
                continue
            print(
                f"{method:<18}{lr:>7g}{survival:>10}{row['loss']:>11.4f}"
                f"{row['alpha']:>9.3f}{row['capblk']:>10.3f}"
                f"{row['rank']:>8.2f}{row['imtop']:>10.2f}"
                f"{row['resid']:>10.2f}{row['fgain']:>8.3f}"
            )


if __name__ == "__main__":
    print("Differential Implicit Y*: implicit_euler and phi1 on the same subspace")
    print(f"device: {DEVICE}")
    for kind in KINDS:
        results = sweep(kind)
        conclusion(results, kind)
    print(
        "\nInterpretation:"
        "\n  linear @ low lr: filter should stay idle (fgain~1, rank~0)"
        "\n  mlp @ lr 0.01: alpha=0 and relstep near Adam -> raw gain is open"
        "\n  mlp high lr: rank>0 and fgain<1 -> the subspace filter is acting"
        "\n  implicit fgain > implicit_euler fgain -> phi1 damps less, as predicted"
        "\n  capblk near 0 while survival holds -> residual C* is not the engine"
        "\n  compare quality only at equal survivor counts"
    )
