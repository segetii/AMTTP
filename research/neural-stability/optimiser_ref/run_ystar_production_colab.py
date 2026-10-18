"""
Production Y*: quality-oriented adaptive gain with continuous blockwise C*.

Upload these four files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_production_colab.py

Then run:

    !python run_ystar_production_colab.py

This is deliberately separate from the startup-only C* experiment. The
handover script remains the clean Extension VII ablation; this script answers
the practical objective: preserve Adam-like gain in safe blocks and retain a
hard guard for dangerous directions that the collapse projector cannot reach.

For each parameter block b:

    r_b       = lr * lambda_b / (2 * c_safety)
    alpha_b   = smoothstep(r_b; risk_start, risk_full)
    P_b       = [1 / (sqrt(vhat_b) + eps)] / active_mean_b ** alpha_b
    lr_eff_b  = min(lr, 2 * c_safety / lambda_b)

alpha=0 is the raw Adam metric; alpha=1 is the stable mean-normalised metric.
Fresh risk is measured in the metric that formed the current force. C* guards
that write immediately; alpha is then raised for the next force and releases
slowly when risk falls. Changing alpha before applying a curvature estimate
measured in the old metric would make the estimate internally inconsistent.
C* remains active throughout and caps only blocks beyond the critical boundary.
The hadaptive current-state controller remains the directional auxiliary.

No claim of guaranteed convergence is implied. This benchmark tests whether the
hybrid closes the low-lr quality gap while improving high-lr survival.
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
from run_ystar_vector_colab import YStarVectorFamily
from run_ystar_vector_handover_colab import YStarVectorHandover


SEEDS8 = tuple(range(8))
METHODS = (
    "Adam",
    "AdamW",
    "vext7",
    "hrobust",
    "hadaptive",
    "production",
)
Z90 = 1.645


class YStarProduction(YStarVectorHandover):
    """Criticality-gated gain plus continuous blockwise C*."""

    def __init__(
        self,
        params,
        lr=0.05,
        risk_start=0.50,
        risk_full=0.90,
        alpha_release=0.95,
        **kwargs,
    ):
        if not 0.0 <= risk_start < risk_full <= 1.0:
            raise ValueError("require 0 <= risk_start < risk_full <= 1")
        if not 0.0 <= alpha_release < 1.0:
            raise ValueError("alpha_release must be in [0, 1)")
        kwargs.pop("mode", None)
        kwargs["cstar"] = True
        # Dynamic gain changes the metric itself, so the production guard
        # rotates one fresh block probe every step instead of every 10 steps.
        kwargs.setdefault("lam_interval", 1)
        super().__init__(params, lr=lr, mode="hadaptive", **kwargs)

        blocks = len(self._blocks)
        tensor_args = {"device": self.device, "dtype": self.state_dtype}
        self.risk_start = float(risk_start)
        self.risk_full = float(risk_full)
        self.alpha_release = float(alpha_release)
        self._alpha_b = torch.ones(blocks, **tensor_args)
        self._criticality_b = torch.ones(blocks, **tensor_args)

        self.alpha_median = 1.0
        self.alpha_min = 1.0
        self.alpha_max = 1.0
        self.criticality_max = 1.0
        self.cstar_cap_fraction = 0.0
        self.cstar_cap_active = True

    def _lambda_vector(self):
        known = [
            hi if hi is not None else avg
            for hi, avg in zip(self._lam_hi, self._lam)
            if hi is not None or avg is not None
        ]
        fallback = max(known) if known else None
        values = []
        for high, average in zip(self._lam_hi, self._lam):
            value = high if high is not None else average
            if value is None:
                value = fallback
            values.append(float(value) if value is not None else float("nan"))
        return torch.tensor(
            values, device=self.device, dtype=self.state_dtype
        )

    def _alpha_target(self):
        lam = self._lambda_vector()
        boundary = 2.0 * self.c_safety
        criticality = self.lr * lam / max(boundary, 1e-12)
        criticality = torch.where(
            torch.isfinite(criticality),
            criticality.clamp_min(0.0),
            torch.ones_like(criticality),
        )

        width = self.risk_full - self.risk_start
        phase = ((criticality - self.risk_start) / width).clamp(0.0, 1.0)
        target = phase.square() * (3.0 - 2.0 * phase)
        return target, criticality

    def _update_alpha(self):
        if not self._ready:
            self._alpha_b.fill_(1.0)
            self._criticality_b.fill_(1.0)
            return

        target, criticality = self._alpha_target()
        released = (
            self.alpha_release * self._alpha_b
            + (1.0 - self.alpha_release) * target
        )
        # Safety engages in one step. Gain is returned slowly to avoid metric
        # oscillation as the curvature estimate moves with the metric itself.
        self._alpha_b = torch.where(
            target > self._alpha_b, target, released
        ).clamp(0.0, 1.0)
        self._criticality_b = criticality

    def _adaptive_force(self, grad, t):
        """Bias-corrected adaptive force with per-block dynamic gain."""
        if self._m1 is None:
            self._m1 = torch.zeros_like(grad)
            self._v2 = torch.zeros_like(grad)
        self._m1 = self.beta1 * self._m1 + (1.0 - self.beta1) * grad
        self._v2 = self.beta2 * self._v2 + (1.0 - self.beta2) * grad.square()
        mhat = self._m1 / (1.0 - self.beta1**t)
        vhat = self._v2 / (1.0 - self.beta2**t)
        metric = 1.0 / (vhat.sqrt() + self.eps)

        self._update_alpha()
        for block, sl in enumerate(self._blocks):
            weights = mhat[sl].abs()
            weight_sum = weights.sum()
            active_scale = (metric[sl] * weights).sum() / (
                weight_sum.clamp_min(1e-16)
            )
            scale = torch.where(
                weight_sum > 1e-16, active_scale, metric[sl].mean()
            ).clamp(1e-16, 1e16)
            alpha = self._alpha_b[block]
            if float(alpha) <= 0.0:
                divisor = torch.ones_like(scale)
            elif float(alpha) >= 1.0:
                # Preserve bit-exact parity with the original normalised plant.
                divisor = scale
            else:
                divisor = torch.exp(alpha * torch.log(scale))
            metric[sl].div_(divisor.clamp_min(1e-16))

        alpha_stats = self._alpha_b.detach()
        self.alpha_median = float(alpha_stats.median())
        self.alpha_min = float(alpha_stats.min())
        self.alpha_max = float(alpha_stats.max())
        self.criticality_max = float(self._criticality_b.max())
        return -(metric * mhat), metric

    def _update_lam(self, grad, metric):
        """Keep curvature monitoring active after calibration."""
        YStarFamily._update_lam(self, grad, metric)
        if self._ready:
            _, self._criticality_b = self._alpha_target()
            self.criticality_max = float(self._criticality_b.max())

    def _lr_cstar(self, lr, n):
        """Continuous hard guard; unlike handover C*, this never disengages."""
        lr_vec = YStarFamily._lr_cstar(self, lr, n)
        block_lrs = torch.stack([lr_vec[sl][0] for sl in self._blocks])
        capped = block_lrs < float(lr) * (1.0 - 1e-7)
        self.cstar_cap_fraction = float(capped.float().mean())
        self.cstar_cap_active = bool(capped.any())
        return lr_vec

    @property
    def alpha_vector(self):
        return self._alpha_b

    @property
    def criticality_vector(self):
        return self._criticality_b


def wilson(successes, total, z=Z90):
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = (
        z
        / denom
        * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total))
    )
    return max(0.0, center - half), min(1.0, center + half)


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name == "vext7":
        return YStarVectorFamily(params, lr=lr, mode="vext7")
    if name in ("hrobust", "hadaptive"):
        return YStarVectorHandover(params, lr=lr, mode=name)
    if name == "production":
        return YStarProduction(params, lr=lr)
    raise KeyError(name)


def _flat_params(model):
    return torch.cat(
        [p.detach().reshape(-1) for p in model.parameters()]
    ).clone()


def run(name, lr, seed, kind="mlp"):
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
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    active_blocks = []
    controls = []
    alphas = []
    cap_fractions = []
    criticalities = []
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
                p.grad.detach().reshape(-1)
                for p in model.parameters()
                if p.grad is not None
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
                cap_fractions.append(float(optimizer.cstar_cap_fraction))
                criticalities.append(float(optimizer.criticality_max))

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
        "capblk": float(np.mean(cap_fractions)) if cap_fractions else 0.0,
        "critmax": (
            float(np.median(criticalities)) if criticalities else 0.0
        ),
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
    return {
        "survived": survived,
        "total": total,
        "lo": lo,
        "hi": hi,
        "loss": float(np.median(losses)),
        "q1": float(np.percentile(losses, 25)),
        "q3": float(np.percentile(losses, 75)),
        "r2": float(np.median([result["r2"] for result in good])),
        "relstep": float(np.median([r["relstep"] for r in good])),
        "actblk": float(np.median([r["actblk"] for r in good])),
        "u50": float(np.median([r["u50"] for r in good])),
        "alpha": float(np.median([r["alpha"] for r in good])),
        "capblk": float(np.median([r["capblk"] for r in good])),
        "critmax": float(np.median([r["critmax"] for r in good])),
        "ortherr": float(np.max([r["ortherr"] for r in good])),
    }


def print_row(method, row):
    survival = f"{row['survived']}/{row['total']}"
    interval = f"[{row['lo']:.2f},{row['hi']:.2f}]"
    if row["loss"] is None:
        print(
            f"{method:<13}{survival:>9}{interval:>14}{'fail':>11}"
            f"{'n/a':>9}{'n/a':>12}{'n/a':>9}{'n/a':>8}"
            f"{'n/a':>8}{'n/a':>9}{'n/a':>9}{'n/a':>13}",
            flush=True,
        )
        return
    print(
        f"{method:<13}{survival:>9}{interval:>14}{row['loss']:>11.4f}"
        f"{row['r2']:>9.4f}{row['relstep']:>12.3e}"
        f"{row['actblk']:>9.3f}{row['u50']:>8.3f}"
        f"{row['alpha']:>8.3f}{row['capblk']:>9.3f}"
        f"{row['critmax']:>9.3f}{row['ortherr']:>13.3e}",
        flush=True,
    )


def sweep():
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 132}")
        print(
            f"mlp | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS} | "
            "production C* is continuous"
        )
        print(f"{'=' * 132}")
        print(
            f"{'method':<13}{'survive':>9}{'90% CI':>14}{'loss':>11}"
            f"{'R2':>9}{'relstep':>12}{'actblk':>9}{'u50':>8}"
            f"{'alpha':>8}{'capblk':>9}{'critmax':>9}{'ortherr':>13}"
        )
        for method in METHODS:
            row = summarise(
                [run(method, lr, seed, "mlp") for seed in SEEDS8]
            )
            table[(lr, method)] = row
            print_row(method, row)
    return table


def conclusion(table):
    print(f"\n{'=' * 132}")
    print("quality among settings with no observed failure (8/8)")
    print(f"{'=' * 132}")
    print(f"{'method':<13}{'best lr':>10}{'best loss':>12}{'clean lrs':>12}")
    for method in METHODS:
        clean = [
            (lr, table[(lr, method)]["loss"])
            for lr in LRS
            if table[(lr, method)]["loss"] is not None
            and table[(lr, method)]["survived"]
            == table[(lr, method)]["total"]
        ]
        if not clean:
            print(f"{method:<13}{'n/a':>10}{'none':>12}{0:>12}")
            continue
        lr, loss = min(clean, key=lambda item: item[1])
        print(f"{method:<13}{lr:>10g}{loss:>12.4f}{len(clean):>12}")

    print(f"\n{'=' * 132}")
    print("production diagnostics by lr")
    print(f"{'=' * 132}")
    print(
        f"{'lr':>7}{'survive':>10}{'loss':>11}{'alpha':>10}"
        f"{'capblk':>10}{'critmax':>10}{'relstep':>12}"
    )
    for lr in LRS:
        row = table[(lr, "production")]
        survival = f"{row['survived']}/{row['total']}"
        if row["loss"] is None:
            print(f"{lr:>7g}{survival:>10}{'fail':>11}")
            continue
        print(
            f"{lr:>7g}{survival:>10}{row['loss']:>11.4f}"
            f"{row['alpha']:>10.3f}{row['capblk']:>10.3f}"
            f"{row['critmax']:>10.3f}{row['relstep']:>12.3e}"
        )


if __name__ == "__main__":
    print("Production Y*: criticality-gated gain plus continuous blockwise C*")
    print(f"device: {DEVICE}")
    results = sweep()
    conclusion(results)
    print(
        "\nInterpretation:"
        "\n  low-lr alpha near 0 and capblk near 0 -> Adam-like quality path"
        "\n  risk raises alpha before capblk rises -> soft stabilization works"
        "\n  capblk rises only at high lr          -> C* remains a hard guard"
        "\n  compare only equal survivor counts when judging quality"
    )
