"""
Gain dial probe: can the missing plant gain be restored without losing safety?

Upload these four files to Colab, then run:

    !python probe_effectiveness_colab.py

The first probe established three things, so they are not re-litigated here:
startup C* costs nothing at low lr, the mean-normalisation of the adaptive
metric accounts for ~96% of the remaining gap against Adam, and the directional
control accounts for the other ~4% once hadaptive restores dormancy.

What is still unknown is whether the gain can be given back. hrobust_raw failed
at high lr, but that paired raw gain with the broken always-on controller. Raw
gain has never been tested against the working dormancy controller.

The metric is normalised by the activity-weighted block mean s_b raised to a
power, which turns the previous binary choice into a continuous dial:

    P_b = [1 / (sqrt(vhat) + eps)] / s_b**alpha

    alpha = 1.00  the stable normalised plant (previous hadaptive)
    alpha = 0.00  the raw plant, whose write is exactly Adam's update

plant_raw (alpha = 0, no control) is the validity check: it must reproduce Adam
to four decimals, otherwise the harness is measuring something other than the
plant. plant_norm (alpha = 1, no control) is the uncontrolled ceiling.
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
    SEEDS,
    failed,
    make_data,
    make_model,
)
from run_ystar_vector_handover_colab import YStarVectorHandover


KINDS = ("mlp", "linear")


class ProbeOptimiser(YStarVectorHandover):
    """Handover optimiser with the plant gain on a continuous dial."""

    def __init__(
        self,
        params,
        lr=0.2,
        mode="hrobust",
        gain_exp=1.0,
        control=True,
        dead=0.0,
        **kwargs,
    ):
        self.gain_exp = float(gain_exp)
        self.control_on = bool(control)
        self.dead = float(dead)
        super().__init__(params, lr=lr, mode=mode, **kwargs)

    def _adaptive_force(self, grad, t):
        alpha = self.gain_exp
        if alpha >= 1.0:
            return super()._adaptive_force(grad, t)

        if self._m1 is None:
            self._m1 = torch.zeros_like(grad)
            self._v2 = torch.zeros_like(grad)
        self._m1 = self.beta1 * self._m1 + (1.0 - self.beta1) * grad
        self._v2 = self.beta2 * self._v2 + (1.0 - self.beta2) * grad.square()
        mhat = self._m1 / (1.0 - self.beta1**t)
        vhat = self._v2 / (1.0 - self.beta2**t)
        metric = 1.0 / (vhat.sqrt() + self.eps)

        if alpha > 0.0:
            for sl in self._blocks:
                weights = mhat[sl].abs()
                weight_sum = weights.sum()
                active_scale = (metric[sl] * weights).sum() / (
                    weight_sum.clamp_min(1e-16)
                )
                scale = torch.where(
                    weight_sum > 1e-16, active_scale, metric[sl].mean()
                )
                metric[sl].div_(scale.clamp_min(1e-16).pow(alpha))
        return -(metric * mhat), metric

    def _mode_targets(self, force, gx, energies, stressed, trial_energies):
        targets = super()._mode_targets(
            force, gx, energies, stressed, trial_energies
        )
        if not self.control_on:
            return torch.zeros_like(targets)
        if self.dead > 0.0:
            span = max(1.0 - self.dead, 1e-6)
            targets = ((targets - self.dead) / span).clamp(0.0, 1.0)
        return targets


CONFIGS = {
    "Adam": None,
    "AdamW": None,
    "plant_norm": dict(gain_exp=1.0, control=False, cstar=False),
    "plant_raw": dict(gain_exp=0.0, control=False, cstar=False),
    "hrobust": dict(mode="hrobust", gain_exp=1.0, control=True, cstar=True),
    "hadaptive": dict(mode="hadaptive", gain_exp=1.0, control=True, cstar=True),
    "hadapt_g75": dict(
        mode="hadaptive", gain_exp=0.75, control=True, cstar=True
    ),
    "hadapt_g50": dict(
        mode="hadaptive", gain_exp=0.50, control=True, cstar=True
    ),
    "hadapt_g25": dict(
        mode="hadaptive", gain_exp=0.25, control=True, cstar=True
    ),
    "hadapt_raw": dict(
        mode="hadaptive", gain_exp=0.0, control=True, cstar=True
    ),
}

METHODS = tuple(CONFIGS)

DIAL = (
    ("hadaptive", 1.00),
    ("hadapt_g75", 0.75),
    ("hadapt_g50", 0.50),
    ("hadapt_g25", 0.25),
    ("hadapt_raw", 0.00),
)


def make_probe(name, model, lr):
    config = CONFIGS[name]
    if config is None:
        params = list(model.parameters())
        if name == "Adam":
            return torch.optim.Adam(params, lr=lr)
        return torch.optim.AdamW(params, lr=lr)
    config = dict(config)
    mode = config.pop("mode", "hrobust")
    return ProbeOptimiser(model.parameters(), lr=lr, mode=mode, **config)


def _flat_params(model):
    return torch.cat(
        [p.detach().reshape(-1) for p in model.parameters()]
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
    optimizer = make_probe(name, model, lr)
    ystar = isinstance(optimizer, ProbeOptimiser)
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    step_norms = []
    controls = []
    active_blocks = []
    cstar_active = []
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
            scale = float(before.norm())
            step_norms.append(moved)
            rel_steps.append(moved / max(scale, 1e-12))

            if ystar:
                controls.extend(optimizer.u_vector.detach().cpu().tolist())
                active_blocks.append(float(optimizer.block_active_fraction))
                cstar_active.append(float(optimizer.startup_cstar_active))
                ortherr.append(float(optimizer.orthogonal_error))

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
        "stepnorm": float(np.median(step_norms)) if step_norms else 0.0,
        "actblk": float(np.mean(active_blocks)) if active_blocks else 0.0,
        "u50": float(np.median(controls)) if controls else 0.0,
        "umax": float(np.max(controls)) if controls else 0.0,
        "cstar": float(np.mean(cstar_active)) if cstar_active else 0.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
    }


def aggregate(kind, table):
    print(f"\n{'=' * 140}")
    print(f"{kind} | device={DEVICE} | seeds={SEEDS} | epochs={EPOCHS}")
    print(f"{'=' * 140}")
    print(
        f"{'method':<14}{'lr':>7}{'fail':>8}{'loss':>11}{'R2':>9}"
        f"{'relstep':>12}{'stepnorm':>11}{'actblk':>9}{'u50':>8}"
        f"{'umax':>8}{'C*frac':>9}{'ortherr':>13}"
    )
    for lr in LRS:
        for method in METHODS:
            results = [run(method, lr, seed, kind) for seed in SEEDS]
            good = [r for r in results if r is not None]
            failures = len(results) - len(good)
            if not good:
                table[(kind, lr, method)] = None
                print(
                    f"{method:<14}{lr:>7g}{failures:>5}/{len(SEEDS)}"
                    f"{'n/a':>11}{'n/a':>9}{'n/a':>12}{'n/a':>11}"
                    f"{'n/a':>9}{'n/a':>8}{'n/a':>8}{'n/a':>9}{'n/a':>13}",
                    flush=True,
                )
                continue
            row = {
                "fail": failures,
                "loss": float(np.median([r["loss"] for r in good])),
                "r2": float(np.median([r["r2"] for r in good])),
                "relstep": float(np.median([r["relstep"] for r in good])),
                "stepnorm": float(np.median([r["stepnorm"] for r in good])),
                "actblk": float(np.median([r["actblk"] for r in good])),
                "u50": float(np.median([r["u50"] for r in good])),
                "umax": float(np.max([r["umax"] for r in good])),
                "cstar": float(np.median([r["cstar"] for r in good])),
                "ortherr": float(np.max([r["ortherr"] for r in good])),
            }
            table[(kind, lr, method)] = row
            print(
                f"{method:<14}{lr:>7g}{failures:>5}/{len(SEEDS)}"
                f"{row['loss']:>11.4f}{row['r2']:>9.4f}"
                f"{row['relstep']:>12.3e}{row['stepnorm']:>11.4f}"
                f"{row['actblk']:>9.3f}{row['u50']:>8.3f}{row['umax']:>8.3f}"
                f"{row['cstar']:>9.3f}{row['ortherr']:>13.3e}",
                flush=True,
            )
        print("-" * 140, flush=True)


def _cell(table, kind, lr, method, key):
    row = table.get((kind, lr, method))
    return None if row is None else row[key]


def _fmt(value, spec=">11.4f"):
    return format(value, spec) if value is not None else format("fail", ">11")


def dial_tables(table):
    print(f"\n{'=' * 140}")
    print("gain dial: median loss as alpha goes from normalised (1.0) to raw (0.0)")
    print(f"{'=' * 140}")
    header = f"{'kind':<8}{'lr':>7}{'Adam':>11}{'plant_norm':>12}"
    for _, alpha in DIAL:
        header += f"{'a=' + format(alpha, '.2f'):>12}"
    print(header)
    for kind in KINDS:
        for lr in LRS:
            line = (
                f"{kind:<8}{lr:>7g}"
                f"{_fmt(_cell(table, kind, lr, 'Adam', 'loss'))}"
                f"{_fmt(_cell(table, kind, lr, 'plant_norm', 'loss'), '>12.4f')}"
            )
            for method, _ in DIAL:
                line += _fmt(
                    _cell(table, kind, lr, method, "loss"), ">12.4f"
                )
            print(line)

    print(f"\n{'=' * 140}")
    print("gain dial: median relative step ||dtheta||/||theta||")
    print(f"{'=' * 140}")
    header = f"{'kind':<8}{'lr':>7}{'Adam':>12}{'plant_norm':>12}"
    for _, alpha in DIAL:
        header += f"{'a=' + format(alpha, '.2f'):>12}"
    print(header)
    for kind in KINDS:
        for lr in LRS:
            line = (
                f"{kind:<8}{lr:>7g}"
                f"{_fmt(_cell(table, kind, lr, 'Adam', 'relstep'), '>12.3e')}"
                f"{_fmt(_cell(table, kind, lr, 'plant_norm', 'relstep'), '>12.3e')}"
            )
            for method, _ in DIAL:
                line += _fmt(
                    _cell(table, kind, lr, method, "relstep"), ">12.3e"
                )
            print(line)

    print(f"\n{'=' * 140}")
    print("survival and best loss over all lr")
    print(f"{'=' * 140}")
    print(
        f"{'kind':<8}{'method':<14}{'lr survived':>13}{'best lr':>9}"
        f"{'best loss':>12}"
    )
    for kind in KINDS:
        for method in METHODS:
            candidates = [
                (lr, _cell(table, kind, lr, method, "loss"))
                for lr in LRS
                if _cell(table, kind, lr, method, "loss") is not None
            ]
            survived = sum(
                1
                for lr in LRS
                if (table.get((kind, lr, method)) or {}).get("fail") == 0
            )
            tag = f"{survived}/{len(LRS)}"
            if not candidates:
                print(f"{kind:<8}{method:<14}{tag:>13}{'n/a':>9}{'fail':>12}")
                continue
            lr, loss = min(candidates, key=lambda item: item[1])
            print(f"{kind:<8}{method:<14}{tag:>13}{lr:>9g}{loss:>12.4f}")


if __name__ == "__main__":
    print("Gain dial probe: restoring plant gain under dormancy control")
    print(f"device: {DEVICE}")
    table = {}
    for kind in KINDS:
        aggregate(kind, table)
    dial_tables(table)
    print(
        "\nReading the result:"
        "\n  plant_raw must equal Adam            -> harness still valid"
        "\n  loss falls as alpha falls, no new fails -> gain can be restored"
        "\n  fails appear below some alpha        -> that alpha is the safe limit"
        "\n  loss flat in alpha                   -> gain is not the lever after all"
    )
