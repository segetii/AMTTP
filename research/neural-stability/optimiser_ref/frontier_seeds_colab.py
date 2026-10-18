"""
Frontier study: place the gain-dial safety boundary with 8 seeds.

Upload these five files to Colab, then run:

    !python frontier_seeds_colab.py

The 3-seed dial probe found that the largest safe gain restoration shrinks as
the learning rate rises, but it could not place the boundary: a 1/3 failure is
almost no evidence, and the dial was visibly non-monotone (alpha 0.50 failed
once at lr 0.05 while alpha 0.25 failed none).

This runs the full alpha grid on the MLP at 8 seeds and reports a Wilson 90%
interval on the survival rate, so each boundary claim comes with the precision
it actually has. Seeds 0-2 are the same ones used before, so the earlier rows
should reappear inside these results.

Quality is reported as median and interquartile range over surviving seeds.
A median from 2 survivors and a median from 8 are not the same evidence, and
the survivor count is printed next to every number.

Only the MLP is swept. The linear model had zero failures at every alpha and
every learning rate, so it has no frontier to locate.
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
    failed,
    make_data,
    make_model,
)
from probe_effectiveness_colab import ProbeOptimiser


SEEDS8 = tuple(range(8))
ALPHAS = (1.00, 0.75, 0.50, 0.25, 0.00)
BASELINES = ("Adam", "AdamW")
KIND = "mlp"
Z90 = 1.645


def wilson(successes, total, z=Z90):
    """Wilson score interval, so a small-sample rate is not read as exact."""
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


def _train(make_opt, lr, seed):
    torch.manual_seed(seed)
    x, y = make_data(seed)
    split = int(0.8 * len(x))
    train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x[:split], y[:split]),
        batch_size=128,
        shuffle=True,
        pin_memory=DEVICE.type == "cuda",
    )
    model = make_model(KIND).to(DEVICE)
    optimizer = make_opt(model, lr)
    ystar = isinstance(optimizer, ProbeOptimiser)
    criterion = nn.MSELoss()
    initial = None

    rel_steps = []
    controls = []
    active_blocks = []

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

            before = torch.cat(
                [p.detach().reshape(-1) for p in model.parameters()]
            ).clone()
            optimizer.step()
            after = torch.cat(
                [p.detach().reshape(-1) for p in model.parameters()]
            )

            moved = float((after - before).norm())
            scale = float(before.norm())
            rel_steps.append(moved / max(scale, 1e-12))

            if ystar:
                controls.extend(optimizer.u_vector.detach().cpu().tolist())
                active_blocks.append(float(optimizer.block_active_fraction))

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
    }


def run_baseline(name, lr, seed):
    def make_opt(model, lr_value):
        params = list(model.parameters())
        if name == "Adam":
            return torch.optim.Adam(params, lr=lr_value)
        return torch.optim.AdamW(params, lr=lr_value)

    return _train(make_opt, lr, seed)


def run_alpha(alpha, lr, seed):
    def make_opt(model, lr_value):
        return ProbeOptimiser(
            model.parameters(),
            lr=lr_value,
            mode="hadaptive",
            gain_exp=alpha,
            control=True,
            cstar=True,
        )

    return _train(make_opt, lr, seed)


def summarise(label, results):
    good = [r for r in results if r is not None]
    n = len(results)
    k = len(good)
    lo, hi = wilson(k, n)
    if not good:
        return {
            "label": label,
            "survived": k,
            "total": n,
            "lo": lo,
            "hi": hi,
            "loss": None,
            "q1": None,
            "q3": None,
            "relstep": None,
            "actblk": None,
            "u50": None,
        }
    losses = [r["loss"] for r in good]
    return {
        "label": label,
        "survived": k,
        "total": n,
        "lo": lo,
        "hi": hi,
        "loss": float(np.median(losses)),
        "q1": float(np.percentile(losses, 25)),
        "q3": float(np.percentile(losses, 75)),
        "relstep": float(np.median([r["relstep"] for r in good])),
        "actblk": float(np.median([r["actblk"] for r in good])),
        "u50": float(np.median([r["u50"] for r in good])),
    }


def print_row(row):
    survival = f"{row['survived']}/{row['total']}"
    band = f"[{row['lo']:.2f},{row['hi']:.2f}]"
    if row["loss"] is None:
        print(
            f"{row['label']:<14}{survival:>9}{band:>14}"
            f"{'fail':>11}{'n/a':>18}{'n/a':>12}{'n/a':>9}{'n/a':>8}",
            flush=True,
        )
        return
    iqr = f"{row['q1']:.4f}-{row['q3']:.4f}"
    print(
        f"{row['label']:<14}{survival:>9}{band:>14}"
        f"{row['loss']:>11.4f}{iqr:>18}"
        f"{row['relstep']:>12.3e}{row['actblk']:>9.3f}{row['u50']:>8.3f}",
        flush=True,
    )


def sweep():
    table = {}
    for lr in LRS:
        print(f"\n{'=' * 112}")
        print(f"{KIND} | lr={lr} | seeds={SEEDS8} | epochs={EPOCHS}")
        print(f"{'=' * 112}")
        print(
            f"{'method':<14}{'survive':>9}{'90% CI':>14}"
            f"{'median':>11}{'IQR':>18}{'relstep':>12}"
            f"{'actblk':>9}{'u50':>8}"
        )
        for name in BASELINES:
            row = summarise(
                name, [run_baseline(name, lr, s) for s in SEEDS8]
            )
            table[(lr, name)] = row
            print_row(row)
        for alpha in ALPHAS:
            label = f"a={alpha:.2f}"
            row = summarise(
                label, [run_alpha(alpha, lr, s) for s in SEEDS8]
            )
            table[(lr, alpha)] = row
            print_row(row)
    return table


def frontier(table):
    print(f"\n{'=' * 112}")
    print("frontier: how far the gain dial can be opened at each lr")
    print(f"{'=' * 112}")
    print(
        f"{'lr':>7}{'lowest 8/8 a':>14}{'loss':>10}"
        f"{'CI low there':>15}{'highest fail a':>16}{'best 8/8 loss':>18}"
    )
    for lr in LRS:
        perfect = None
        broke = None
        best = None
        for alpha in sorted(ALPHAS):
            row = table.get((lr, alpha))
            if row is None:
                continue
            if (
                row["loss"] is not None
                and row["survived"] == row["total"]
                and perfect is None
            ):
                perfect = (alpha, row["loss"], row["lo"])
            if row["survived"] != row["total"]:
                broke = alpha
        for alpha in ALPHAS:
            row = table.get((lr, alpha))
            if row is None or row["loss"] is None:
                continue
            if row["survived"] != row["total"]:
                continue
            if best is None or row["loss"] < best[1]:
                best = (alpha, row["loss"])
        p_txt = f"{perfect[0]:.2f}" if perfect else "none"
        p_loss = f"{perfect[1]:.4f}" if perfect else "n/a"
        p_lo = f"{perfect[2]:.3f}" if perfect else "n/a"
        b_txt = f"{best[1]:.4f} (a={best[0]:.2f})" if best else "none"
        broke_txt = f"{broke:.2f}" if broke is not None else "none"
        print(
            f"{lr:>7g}{p_txt:>14}{p_loss:>10}"
            f"{p_lo:>15}{broke_txt:>16}{b_txt:>18}"
        )

    print(f"\n{'=' * 112}")
    print("baselines and best controlled setting, 8/8 survivors only")
    print(f"{'=' * 112}")
    print(f"{'method':<14}{'best lr':>9}{'best loss':>12}{'survive':>10}")
    for name in BASELINES:
        candidates = [
            (lr, table[(lr, name)]["loss"])
            for lr in LRS
            if table.get((lr, name))
            and table[(lr, name)]["loss"] is not None
            and table[(lr, name)]["survived"] == table[(lr, name)]["total"]
        ]
        if not candidates:
            print(f"{name:<14}{'n/a':>9}{'no 8/8':>12}{'-':>10}")
            continue
        lr, loss = min(candidates, key=lambda item: item[1])
        print(f"{name:<14}{lr:>9g}{loss:>12.4f}{'8/8':>10}")
    for alpha in ALPHAS:
        candidates = [
            (lr, table[(lr, alpha)]["loss"])
            for lr in LRS
            if table.get((lr, alpha))
            and table[(lr, alpha)]["loss"] is not None
            and table[(lr, alpha)]["survived"] == table[(lr, alpha)]["total"]
        ]
        label = f"a={alpha:.2f}"
        if not candidates:
            print(f"{label:<14}{'n/a':>9}{'no 8/8':>12}{'-':>10}")
            continue
        lr, loss = min(candidates, key=lambda item: item[1])
        print(f"{label:<14}{lr:>9g}{loss:>12.4f}{'8/8':>10}")


if __name__ == "__main__":
    print("Frontier study: 8 seeds per point, Wilson 90% survival intervals")
    print(f"device: {DEVICE}")
    table = sweep()
    frontier(table)
    print(
        "\nReading the result:"
        "\n  at 8 seeds a perfect 8/8 still only bounds survival above ~0.75,"
        "\n  so 8/8 means 'no failure observed', not 'cannot fail'"
        "\n  7/8 drops the lower bound to ~0.59 and is much weaker evidence"
        "\n  compare quality only between points with equal survivor counts"
    )
