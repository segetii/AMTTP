"""
CDCT Geometry Y*: always-on plant floor + dormant Ext VII + margin abstain.

Upload these five files to Colab:

    run_ystar_family_colab.py
    run_ystar_vector_colab.py
    run_ystar_vector_handover_colab.py
    run_ystar_geometry_colab.py
    run_ystar_geometry_cdct_colab.py

Then run:

    !python run_ystar_geometry_cdct_colab.py

CDCT mapping (Canonical Dynamic Control Theory):

    plant floor  <->  always-on geometric restore (-g_X)
                      residual mean-norm alpha_min, never snap to 0
    Ext VII u    <->  modulator Gamma * alpha on g_X only
                      dormant unless certified excursion
    margin gate  <->  CBG Theorem A light borrow:
                      fire only if M > margin_tol * delta, else abstain

Shared Ext VII law (unchanged):

    F_eff = F - u <F,g_X>_+ / ||g_X||^2 g_X

Compared against Adam / hadaptive / geo_base.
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
from run_ystar_geometry_colab import (
    GEOMETRY_VARIANTS,
    KAPPA_NORM,
    YStarGeometry,
    wilson,
)
from run_ystar_vector_handover_colab import YStarVectorHandover


SEEDS8 = tuple(range(8))
KINDS = ("linear", "mlp")
ALPHA_MIN = 0.03
MARGIN_TOL = 2.0
METHODS = (
    "Adam",
    "AdamW",
    "hadaptive",
    "geo_base",
    "geo_cdct",
)


class YStarGeometryCDCT(YStarGeometry):
    """geo_base certificates + CDCT plant floor + margin abstain."""

    def __init__(
        self,
        params,
        lr=0.05,
        kappa_theta=3.0,
        kappa_norm=KAPPA_NORM,
        growth_rel=0.02,
        alpha_release=0.95,
        alpha_min=ALPHA_MIN,
        margin_tol=MARGIN_TOL,
        **kwargs,
    ):
        if not 0.0 < alpha_min < 1.0:
            raise ValueError("alpha_min must be in (0, 1)")
        if margin_tol < 0.0:
            raise ValueError("margin_tol must be >= 0")
        # Construct as geo_base so snap/hyst/guard stay off.
        kwargs.pop("variant", None)
        super().__init__(
            params,
            lr=lr,
            variant="geo_base",
            kappa_theta=kappa_theta,
            kappa_norm=kappa_norm,
            growth_rel=growth_rel,
            alpha_release=alpha_release,
            **kwargs,
        )
        self.variant = "geo_cdct"
        self.handover_mode = "geometry_cdct"
        self.snap_alpha = False
        self.use_hysteresis = False
        self.fast_guard = False
        self.alpha_min = float(alpha_min)
        self.margin_tol = float(margin_tol)

        blocks = len(self._blocks)
        self._abstain_b = torch.zeros(
            blocks, device=self.device, dtype=torch.bool
        )
        self.abstain_fraction = 0.0
        self.certified_fraction = 0.0

    def _certificate(self, force, gx, energies):
        q, positive = self._robust_state(force, gx, energies)
        if self._scale_b is None:
            self._scale_b = self.theta_b.clone()

        scale = self._scale_b.clamp_min(1e-12)
        enter = torch.isfinite(q) & (q > self.kappa_theta * scale)
        self._latched = enter
        excursion = enter

        if torch.isnan(self._q_prev).all():
            growth = torch.zeros_like(excursion)
            delta = torch.zeros_like(q)
        else:
            lagged = torch.where(
                torch.isfinite(self._q_prev),
                self._q_prev.clamp_min(1e-12),
                q.clamp_min(1e-12),
            )
            growth = torch.isfinite(q) & (
                q > lagged * (1.0 + self.growth_rel)
            )
            # Cheap certificate noise: one-step relative jump past the fire line.
            delta = (q - self._q_prev).abs() / (self.kappa_theta * scale)

        severe = torch.isfinite(q) & (q > self.kappa_norm * scale)

        # Theorem-A style: act only when margin clears estimated error.
        ratio = q / (self.kappa_theta * scale)
        margin = ratio - 1.0
        certified = (
            torch.isfinite(q)
            & (margin > self.margin_tol * delta.clamp_min(0.0))
        )
        fire = positive & excursion & certified
        abstain = positive & excursion & (~certified)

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
        self._abstain_b = abstain
        self.fire_fraction = float(fire.float().mean())
        self.severe_fraction = float(self._severe_b.float().mean())
        self.growth_fraction = float(growth.float().mean())
        self.abstain_fraction = float(abstain.float().mean())
        self.certified_fraction = float(
            (positive & excursion & certified).float().mean()
        )

        target = ((ratio - 1.0) / (ratio + 1.0)).clamp(0.0, 1.0)
        target = torch.where(
            torch.isfinite(q), target, torch.ones_like(target)
        )
        return torch.where(fire, target, torch.zeros_like(target))

    def _update_alpha(self):
        """Always-on plant floor; severe raises toward 1; never snap to 0."""
        if not self._ready:
            self._alpha_b.fill_(1.0)
            return

        floor = self._alpha_b.new_full(self._alpha_b.shape, self.alpha_min)
        severe = self._severe_b.to(dtype=self._alpha_b.dtype)
        # Calm -> alpha_min (passive geometry). Severe -> 1 (full mean-norm).
        target = floor + (1.0 - floor) * severe
        released = (
            self.alpha_release * self._alpha_b
            + (1.0 - self.alpha_release) * target
        )
        # Instant raise under severe; slow release back to the floor.
        self._alpha_b = torch.where(severe > 0.0, target, released)
        self._alpha_b = self._alpha_b.clamp(self.alpha_min, 1.0)


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name == "hadaptive":
        return YStarVectorHandover(params, lr=lr, mode="hadaptive")
    if name == "geo_base":
        return YStarGeometry(params, lr=lr, variant="geo_base")
    if name == "geo_cdct":
        return YStarGeometryCDCT(params, lr=lr)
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
    cdct = isinstance(optimizer, YStarGeometryCDCT)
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
    abstains = []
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
            if cdct:
                abstains.append(float(optimizer.abstain_fraction))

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
        "abstain": float(np.mean(abstains)) if abstains else 0.0,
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
        "abstain",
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
        f"{row['abstain']:>8.3f}{row['ortherr']:>13.3e}",
        flush=True,
    )


def sweep(kind):
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 132}")
        print(
            f"{kind} | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS} | "
            "CDCT geometry vs baselines"
        )
        print(f"{'=' * 132}")
        print(
            f"{'method':<12}{'survive':>9}{'90% CI':>14}{'loss':>11}"
            f"{'R2':>9}{'relstep':>12}{'alpha':>8}{'u50':>8}"
            f"{'fire':>8}{'severe':>8}{'abstain':>8}{'ortherr':>13}"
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
    print(f"{kind} | CDCT diagnostics (alpha floor / fire / abstain)")
    print(f"{'=' * 132}")
    print(
        f"{'method':<12}{'lr':>7}{'survive':>10}{'loss':>11}{'alpha':>9}"
        f"{'fire':>9}{'severe':>9}{'abstain':>9}{'dorm':>9}"
    )
    for method in ("geo_base", "geo_cdct"):
        for lr in LRS:
            row = table[(lr, method)]
            survival = f"{row['survived']}/{row['total']}"
            if row["loss"] is None:
                print(f"{method:<12}{lr:>7g}{survival:>10}{'fail':>11}")
                continue
            print(
                f"{method:<12}{lr:>7g}{survival:>10}{row['loss']:>11.4f}"
                f"{row['alpha']:>9.3f}{row['fire']:>9.3f}"
                f"{row['severe']:>9.3f}{row['abstain']:>9.3f}"
                f"{row['dorm']:>9.3f}"
            )


if __name__ == "__main__":
    print(
        "CDCT Geometry Y*: alpha_min="
        f"{ALPHA_MIN} | margin_tol={MARGIN_TOL} | kappa=3/6"
    )
    print(f"device: {DEVICE}")
    for kind in KINDS:
        results = sweep(kind)
        conclusion(results, kind)
    print(
        "\nHow to read geo_cdct:"
        "\n  alpha should stay near alpha_min when calm (plant floor)"
        "\n  fire should be <= geo_base; abstain catches false excursions"
        "\n  win vs geo_base = better 0.01 loss and/or better high-lr survival"
        "\n  win vs hadaptive = closer Adam quality without losing 0.2/0.5"
        "\n  prefer equal survivor counts when comparing loss"
    )
