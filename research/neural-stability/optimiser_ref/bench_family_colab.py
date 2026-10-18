"""
Fair benchmark for the Y* directional-friction family.

Adam and AdamW are independent, unchanged competitor implementations.
They are never used inside YStarFamily.

The Y* rows are the E baseline plus five designed modes:
unified, robust, adversarial, friction and ext7.

Reported controller diagnostics:
  active   fraction of steps where collapse-aligned friction was applied
  gamma    median detector gain
  ortherr  maximum change to the force component orthogonal to g_X

For a correct directional controller, ortherr should be numerical zero.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from ystar_family import MODES, YStarFamily

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEEDS = (0, 1, 2)
LRS = (0.01, 0.05, 0.2, 0.5)
EPOCHS = 14


def make_data(seed, n=1800, d=30):
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, d, generator=gen)
    w = torch.randn(d, 1, generator=gen)
    y = (x @ w).squeeze(-1) + 0.3 * torch.randn(n, generator=gen)
    return x, y


def make_model(kind, d=30):
    if kind == "linear":
        return nn.Linear(d, 1)
    return nn.Sequential(
        nn.Linear(d, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, 1),
    )


def make_optimizer(name, model, lr):
    params = list(model.parameters())
    if name == "Adam":
        return torch.optim.Adam(params, lr=lr)
    if name == "AdamW":
        return torch.optim.AdamW(params, lr=lr)
    if name in MODES:
        return YStarFamily(params, lr=lr, mode=name)
    raise KeyError(name)


def failed(loss, initial, grad_norm):
    return (
        not math.isfinite(loss)
        or not math.isfinite(grad_norm)
        or grad_norm > 1e7
        or (initial > 1e-6 and loss > 10.0 * initial)
    )


def run(name, lr, seed, kind):
    torch.manual_seed(seed)
    x, y = make_data(seed)
    split = int(0.8 * len(x))
    train = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x[:split], y[:split]),
        batch_size=128,
        shuffle=True,
    )
    model = make_model(kind).to(DEVICE)
    optimizer = make_optimizer(name, model, lr)
    criterion = nn.MSELoss()
    initial = None
    gamma = []
    active = []
    ortherr = []

    for _ in range(EPOCHS):
        for xb, yb in train:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(xb).squeeze(-1), yb)
            value = float(loss)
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
            optimizer.step()

            if isinstance(optimizer, YStarFamily):
                gamma.append(float(optimizer.gamma))
                active.append(float(optimizer.active))
                ortherr.append(float(optimizer.orthogonal_error))

    model.eval()
    with torch.no_grad():
        pred = model(x[split:].to(DEVICE)).squeeze(-1)
        target = y[split:].to(DEVICE)
        if not torch.isfinite(pred).all():
            return None
        loss = float(criterion(pred, target))
        r2 = 1.0 - float(((target - pred) ** 2).sum()) / max(
            float(((target - target.mean()) ** 2).sum()),
            1e-12,
        )

    return {
        "loss": loss,
        "r2": r2,
        "active": float(np.mean(active)) if active else 0.0,
        "gamma": float(np.median(gamma)) if gamma else 0.0,
        "ortherr": float(np.max(ortherr)) if ortherr else 0.0,
    }


METHODS = ("Adam", "AdamW") + MODES


def sweep(kind):
    print(f"\n{'=' * 96}")
    print(f"{kind} | device={DEVICE} | seeds={SEEDS} | Adam is independent")
    print(f"{'=' * 96}")
    print(
        f"{'method':<12}{'lr':>8}{'fail':>8}{'loss':>12}{'R2':>10}"
        f"{'active':>10}{'gamma':>10}{'ortherr':>14}"
    )
    for lr in LRS:
        for method in METHODS:
            results = [run(method, lr, seed, kind) for seed in SEEDS]
            good = [r for r in results if r is not None]
            failures = len(results) - len(good)
            if not good:
                print(
                    f"{method:<12}{lr:>8g}{failures:>5}/{len(SEEDS)}"
                    f"{'n/a':>12}{'n/a':>10}{'n/a':>10}{'n/a':>10}{'n/a':>14}"
                )
                continue
            print(
                f"{method:<12}{lr:>8g}{failures:>5}/{len(SEEDS)}"
                f"{np.median([r['loss'] for r in good]):>12.4f}"
                f"{np.median([r['r2'] for r in good]):>10.4f}"
                f"{np.median([r['active'] for r in good]):>10.3f}"
                f"{np.median([r['gamma'] for r in good]):>10.3f}"
                f"{np.max([r['ortherr'] for r in good]):>14.3e}"
            )


if __name__ == "__main__":
    print("Y* family: selective collapse-direction friction")
    print("Competitors: untouched torch.optim.Adam and AdamW")
    sweep("linear")
    sweep("mlp")
    print("\nRequired invariant: every Y* ortherr remains near floating-point zero.")
