"""
Final Geometry Y* lineup: several slim certificates, one sweep.

Upload these four files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_geometry_colab.py

Then run:

    !python run_ystar_geometry_colab.py

Shared law (BSDT / Ext VII, optimiser-sized):

    F_eff = F - u <F,g_X>_+ / ||g_X||^2 g_X
    u > 0 only under certified excursion on g_X
    no secants, no phi1, no continuous C*
    C* calibration-only; growth is diagnostic only

Final candidates simulated together:

    geo_base   kappa_theta=3, kappa_norm=6, slow alpha release from cal
    geo_snap   same certificates; snap alpha=0 the instant calibration ends
    geo_hyst   snap + hysteresis (enter at 3x scale, exit at 2x scale)
    geo_guard  snap + severe instantly sets alpha=1 (slow release)

Hypothesis:
    leftover Adam gap at lr 0.01 is sticky post-cal mean-norm -> geo_snap
    leftover false fire is scale trap -> geo_hyst
    high-lr deaths need fast plant protection -> geo_guard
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
from run_ystar_vector_handover_colab import YStarVectorHandover


SEEDS8 = tuple(range(8))
KINDS = ("linear", "mlp")
GEOMETRY_VARIANTS = (
    "geo_base",
    "geo_snap",
    "geo_hyst",
    "geo_guard",
)
METHODS = (
    "Adam",
    "AdamW",
    "hadaptive",
) + GEOMETRY_VARIANTS
Z90 = 1.645

# Enter / exit multipliers for hysteresis (exit < enter).
HYST_ENTER = 3.0
HYST_EXIT = 2.0
KAPPA_NORM = 6.0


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


class YStarGeometry(YStarVectorHandover):
    """Certificate-gated Ext VII with named final variants."""

    def __init__(
        self,
        params,
        lr=0.05,
        variant="geo_snap",
        kappa_theta=HYST_ENTER,
        kappa_norm=KAPPA_NORM,
        kappa_exit=HYST_EXIT,
        growth_rel=0.02,
        alpha_release=0.95,
        **kwargs,
    ):
        if variant not in GEOMETRY_VARIANTS:
            raise ValueError(f"unknown geometry variant: {variant}")
        if kappa_norm < kappa_theta:
            raise ValueError("require kappa_norm >= kappa_theta")
        if not 0.0 < kappa_exit <= kappa_theta:
            raise ValueError("require 0 < kappa_exit <= kappa_theta")
        if not 0.0 <= growth_rel <= 1.0:
            raise ValueError("growth_rel must be in [0, 1]")
        if not 0.0 <= alpha_release < 1.0:
            raise ValueError("alpha_release must be in [0, 1)")
        kwargs.pop("mode", None)
        super().__init__(
            params, lr=lr, mode="hadaptive", kappa_theta=kappa_theta, **kwargs
        )
        self.handover_mode = "geometry"
        self.variant = variant
        self.kappa_norm = float(kappa_norm)
        self.kappa_exit = float(kappa_exit)
        self.growth_rel = float(growth_rel)
        self.alpha_release = float(alpha_release)
        self.snap_alpha = variant != "geo_base"
        self.use_hysteresis = variant == "geo_hyst"
        self.fast_guard = variant == "geo_guard"

        blocks = len(self._blocks)
        tensor_args = {"device": self.device, "dtype": self.state_dtype}
        self._alpha_b = torch.zeros(blocks, **tensor_args)
        self._q_prev = torch.full((blocks,), float("nan"), **tensor_args)
        self._fire_b = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )
        self._severe_b = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )
        self._latched = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )
        self._post_cal_snap = False

        self.alpha_median = 0.0
        self.fire_fraction = 0.0
        self.severe_fraction = 0.0
        self.growth_fraction = 0.0

    def _trial_blocks(self, x, energies, delta):
        return torch.zeros(
            len(self._blocks), dtype=torch.bool, device=self.device
        ), energies

    def _certificate(self, force, gx, energies):
        q, positive = self._robust_state(force, gx, energies)
        if self._scale_b is None:
            self._scale_b = self.theta_b.clone()

        scale = self._scale_b.clamp_min(1e-12)
        enter = torch.isfinite(q) & (q > self.kappa_theta * scale)
        hold = torch.isfinite(q) & (q > self.kappa_exit * scale)

        if self.use_hysteresis:
            latched = enter | (self._latched & hold)
            self._latched = latched
            excursion = latched
        else:
            self._latched = enter
            excursion = enter

        if torch.isnan(self._q_prev).all():
            growth = torch.zeros_like(excursion)
        else:
            lagged = torch.where(
                torch.isfinite(self._q_prev),
                self._q_prev.clamp_min(1e-12),
                q.clamp_min(1e-12),
            )
            growth = torch.isfinite(q) & (
                q > lagged * (1.0 + self.growth_rel)
            )

        severe = torch.isfinite(q) & (q > self.kappa_norm * scale)
        fire = positive & excursion

        dormant = (~fire) & torch.isfinite(q)
        rho = torch.where(
            q > self._scale_b,
            torch.full_like(q, self.scale_rho_up),
            torch.full_like(q, self.scale_rho_down),
        )
        tracked = rho * self._scale_b + (1.0 - rho) * q.clamp_min(0.0)
        self._scale_b = torch.where(
            dormant, tracked, self._scale_b
        ).clamp_min(1e-12)
        self.dormant_fraction = float(dormant.float().mean())

        self._q_prev = q.detach()
        self._fire_b = fire
        self._severe_b = severe & positive
        self.fire_fraction = float(fire.float().mean())
        self.severe_fraction = float(self._severe_b.float().mean())
        self.growth_fraction = float(growth.float().mean())

        ratio = q / (self.kappa_theta * scale)
        target = ((ratio - 1.0) / (ratio + 1.0)).clamp(0.0, 1.0)
        target = torch.where(
            torch.isfinite(q), target, torch.ones_like(target)
        )
        return torch.where(fire, target, torch.zeros_like(target))

    def _mode_targets(self, force, gx, energies, stressed, trial_energies):
        del stressed, trial_energies
        return self._certificate(force, gx, energies)

    def _clip_u_vec(self, target):
        return target.clamp(0.0, 1.0)

    def _update_alpha(self):
        if not self._ready:
            self._alpha_b.fill_(1.0)
            self._post_cal_snap = False
            return

        # Drop calibration mean-norm immediately for snap/hyst/guard.
        if self.snap_alpha and not self._post_cal_snap:
            self._alpha_b.zero_()
            self._post_cal_snap = True

        target = self._severe_b.to(dtype=self._alpha_b.dtype)
        if self.fast_guard:
            # Instant plant protection under severe; slow release when calm.
            released = (
                self.alpha_release * self._alpha_b
                + (1.0 - self.alpha_release) * target
            )
            self._alpha_b = torch.where(target > 0.0, torch.ones_like(target), released)
        else:
            released = (
                self.alpha_release * self._alpha_b
                + (1.0 - self.alpha_release) * target
            )
            self._alpha_b = torch.where(
                target > self._alpha_b, target, released
            )
        self._alpha_b = self._alpha_b.clamp(0.0, 1.0)

    def _adaptive_force(self, grad, t):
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
            alpha = float(self._alpha_b[block])
            if alpha <= 0.0:
                continue
            weights = mhat[sl].abs()
            weight_sum = weights.sum()
            active_scale = (metric[sl] * weights).sum() / (
                weight_sum.clamp_min(1e-16)
            )
            scale = torch.where(
                weight_sum > 1e-16, active_scale, metric[sl].mean()
            ).clamp(1e-16, 1e16)
            if alpha >= 1.0:
                divisor = scale
            else:
                divisor = torch.exp(alpha * torch.log(scale))
            metric[sl].div_(divisor.clamp_min(1e-16))

        self.alpha_median = float(self._alpha_b.detach().median())
        return -(metric * mhat), metric


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name == "hadaptive":
        return YStarVectorHandover(params, lr=lr, mode="hadaptive")
    if name in GEOMETRY_VARIANTS:
        return YStarGeometry(params, lr=lr, variant=name)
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
    geometry = isinstance(optimizer, YStarGeometry)
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    controls = []
    active_blocks = []
    alphas = []
    fires = []
    severes = []
    growths = []
    dormant = []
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
                dormant.append(
                    float(getattr(optimizer, "dormant_fraction", 0.0))
                )
            if geometry:
                alphas.append(float(optimizer.alpha_median))
                fires.append(float(optimizer.fire_fraction))
                severes.append(float(optimizer.severe_fraction))
                growths.append(float(optimizer.growth_fraction))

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
            1.0 if (ystar and not geometry) else 0.0
        ),
        "fire": float(np.mean(fires)) if fires else 0.0,
        "severe": float(np.mean(severes)) if severes else 0.0,
        "growth": float(np.mean(growths)) if growths else 0.0,
        "dorm": float(np.mean(dormant)) if dormant else 0.0,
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
    keys = (
        "r2",
        "relstep",
        "actblk",
        "u50",
        "alpha",
        "fire",
        "severe",
        "growth",
        "dorm",
    )
    row = {
        "survived": survived,
        "total": total,
        "lo": lo,
        "hi": hi,
        "loss": float(np.median([result["loss"] for result in good])),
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
            f"{method:<12}{survival:>9}{interval:>14}{'fail':>11}"
            f"{'n/a':>9}{'n/a':>12}{'n/a':>8}{'n/a':>8}"
            f"{'n/a':>8}{'n/a':>8}{'n/a':>8}{'n/a':>13}",
            flush=True,
        )
        return
    print(
        f"{method:<12}{survival:>9}{interval:>14}{row['loss']:>11.4f}"
        f"{row['r2']:>9.4f}{row['relstep']:>12.3e}"
        f"{row['alpha']:>8.3f}{row['u50']:>8.3f}"
        f"{row['fire']:>8.3f}{row['severe']:>8.3f}"
        f"{row['growth']:>8.3f}{row['ortherr']:>13.3e}",
        flush=True,
    )


def sweep(kind):
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 132}")
        print(
            f"{kind} | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS} | "
            "final geometry lineup"
        )
        print(f"{'=' * 132}")
        print(
            f"{'method':<12}{'survive':>9}{'90% CI':>14}{'loss':>11}"
            f"{'R2':>9}{'relstep':>12}{'alpha':>8}{'u50':>8}"
            f"{'fire':>8}{'severe':>8}{'growth':>8}{'ortherr':>13}"
        )
        for method in METHODS:
            row = summarise(
                [run(method, lr, seed, kind) for seed in SEEDS8]
            )
            table[(lr, method)] = row
            print_row(method, row)
    return table


def conclusion(table, kind):
    print(f"\n{'=' * 132}")
    print(f"{kind} | quality among settings with no observed failure (8/8)")
    print(f"{'=' * 132}")
    print(f"{'method':<12}{'best lr':>10}{'best loss':>12}{'clean lrs':>12}")
    for method in METHODS:
        clean = [
            (lr, table[(lr, method)]["loss"])
            for lr in LRS
            if table[(lr, method)]["loss"] is not None
            and table[(lr, method)]["survived"]
            == table[(lr, method)]["total"]
        ]
        if not clean:
            print(f"{method:<12}{'n/a':>10}{'none':>12}{0:>12}")
            continue
        lr, loss = min(clean, key=lambda item: item[1])
        print(f"{method:<12}{lr:>10g}{loss:>12.4f}{len(clean):>12}")

    print(f"\n{'=' * 132}")
    print(f"{kind} | geometry variant diagnostics")
    print(f"{'=' * 132}")
    print(
        f"{'method':<12}{'lr':>7}{'survive':>10}{'loss':>11}{'alpha':>9}"
        f"{'fire':>9}{'severe':>9}{'u50':>9}{'dorm':>9}"
    )
    for method in GEOMETRY_VARIANTS:
        for lr in LRS:
            row = table[(lr, method)]
            survival = f"{row['survived']}/{row['total']}"
            if row["loss"] is None:
                print(f"{method:<12}{lr:>7g}{survival:>10}{'fail':>11}")
                continue
            print(
                f"{method:<12}{lr:>7g}{survival:>10}{row['loss']:>11.4f}"
                f"{row['alpha']:>9.3f}{row['fire']:>9.3f}"
                f"{row['severe']:>9.3f}{row['u50']:>9.3f}"
                f"{row['dorm']:>9.3f}"
            )


if __name__ == "__main__":
    print("Final Geometry Y* lineup: base / snap / hyst / guard")
    print(f"device: {DEVICE}")
    for kind in KINDS:
        results = sweep(kind)
        conclusion(results, kind)
    print(
        "\nHow to pick a winner:"
        "\n  geo_snap  wins if mlp@0.01 moves toward Adam and alpha~0"
        "\n  geo_hyst  wins if fire drops further without hurting 0.05 quality"
        "\n  geo_guard wins if mlp@0.5 survival rises toward hadaptive 6/8"
        "\n  geo_base  is the previous kappa=3/6 reference"
        "\n  prefer equal survivor counts when comparing loss"
    )
