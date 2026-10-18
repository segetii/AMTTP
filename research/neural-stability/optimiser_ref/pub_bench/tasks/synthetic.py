"""T0: synthetic regression — linear and MLP (matches existing Colab protocol)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

_REF = Path(__file__).resolve().parent.parent.parent
if str(_REF) not in sys.path:
    sys.path.insert(0, str(_REF))

from ..gpu_util import make_loader_kwargs
from run_ystar_family_colab import make_data, make_model  # noqa: E402

from . import TaskBundle


def _evaluate_regression(model, device, x_test, y_test, criterion):
    model.eval()
    with torch.no_grad():
        pred = model(x_test.to(device, non_blocking=True)).squeeze(-1)
        target = y_test.to(device, non_blocking=True)
        if not torch.isfinite(pred).all():
            return {"loss": float("nan"), "r2": float("nan")}
        loss = float(criterion(pred, target))
        denom = max(float(((target - target.mean()) ** 2).sum()), 1e-12)
        r2 = 1.0 - float(((target - pred) ** 2).sum()) / denom
    return {"loss": loss, "r2": r2}


def build_synthetic(kind: str, seed: int, batch_size: int = 256) -> TaskBundle:
    if kind not in ("linear", "mlp"):
        raise ValueError(kind)
    torch.manual_seed(seed)
    x, y = make_data(seed)
    split = int(0.8 * len(x))
    g = torch.Generator().manual_seed(seed)
    train = DataLoader(
        TensorDataset(x[:split], y[:split]),
        batch_size=batch_size,
        **make_loader_kwargs(True, g),
    )
    test = DataLoader(
        TensorDataset(x[split:], y[split:]),
        batch_size=batch_size,
        **make_loader_kwargs(False),
    )
    model = make_model(kind)
    criterion = nn.MSELoss()
    x_te, y_te = x[split:], y[split:]

    def evaluate(m, device):
        return _evaluate_regression(m, device, x_te, y_te, criterion)

    name = f"synthetic_{kind}"
    return TaskBundle(
        name=name,
        model=model,
        train_loader=train,
        test_loader=test,
        criterion=criterion,
        metric_name="loss",
        metric_higher_is_better=False,
        evaluate=evaluate,
        prepare_batch=lambda xb, yb: (xb, yb),
    )
