"""Tabular / tree algorithm-class track (separate claim from neural optimisers).

Trees are not Adam-step peers. This suite answers: on the same flat-feature
supervised tasks, how do gradient NN+Y* methods compare to classical
non-gradient learners (LightGBM, XGBoost, RandomForest).
"""
from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .optimizers import is_ystar, make_optimizer
from .registry import SEEDS8

# Reuse failure rule for neural tabular runs
import sys

_REF = Path(__file__).resolve().parent.parent
if str(_REF) not in sys.path:
    sys.path.insert(0, str(_REF))

from run_ystar_family_colab import failed  # noqa: E402


TABULAR_TREE_METHODS = (
    "lightgbm",
    "xgboost",
    "random_forest",
)
TABULAR_NN_METHODS = (
    "Adam",
    "hadaptive",
    "geo_base",
)
TABULAR_METHODS = TABULAR_TREE_METHODS + TABULAR_NN_METHODS


def check_tabular_imports(methods=None) -> dict:
    """Verify Colab-default packages resolve. Call before the tabular suite.

    Expected imports (standard Colab / pip names):
      sklearn.ensemble.RandomForestClassifier
      lightgbm.LGBMClassifier
      xgboost.XGBClassifier
    """
    methods = tuple(methods or TABULAR_TREE_METHODS)
    status = {}
    if "random_forest" in methods:
        try:
            from sklearn.ensemble import RandomForestClassifier  # noqa: F401

            status["sklearn"] = "ok"
        except ImportError as exc:
            raise ImportError(
                "random_forest needs sklearn "
                "(Colab: already present; else pip install scikit-learn)"
            ) from exc
    if "lightgbm" in methods:
        try:
            import lightgbm as lgb  # noqa: F401
            from lightgbm import LGBMClassifier  # noqa: F401

            status["lightgbm"] = "ok"
        except ImportError as exc:
            raise ImportError(
                "lightgbm not importable "
                "(Colab: !pip install -q lightgbm if missing)"
            ) from exc
    if "xgboost" in methods:
        try:
            import xgboost as xgb  # noqa: F401
            from xgboost import XGBClassifier  # noqa: F401

            status["xgboost"] = "ok"
        except ImportError as exc:
            raise ImportError(
                "xgboost not importable "
                "(Colab: !pip install -q xgboost if missing)"
            ) from exc
    return status


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_synthetic_tabular(seed: int, n: int = 4000, d: int = 40, n_classes: int = 4):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d)).astype(np.float32)
    w = rng.normal(size=(d, n_classes)).astype(np.float32)
    logits = x @ w
    y = logits.argmax(axis=1).astype(np.int64)
    split = int(0.8 * n)
    return x[:split], y[:split], x[split:], y[split:]


def make_fashion_tabular(
    seed: int,
    data_root: str = "./data",
    max_train: int = 12000,
    max_test: int = 4000,
):
    import torchvision
    import torchvision.transforms as T

    tf = T.ToTensor()
    train_ds = torchvision.datasets.FashionMNIST(
        data_root, train=True, download=True, transform=tf
    )
    test_ds = torchvision.datasets.FashionMNIST(
        data_root, train=False, download=True, transform=tf
    )
    g = torch.Generator().manual_seed(seed)
    tr_idx = torch.randperm(len(train_ds), generator=g)[:max_train]
    te_idx = torch.randperm(len(test_ds), generator=g)[:max_test]

    def _pack(ds, idx):
        # Vectorised stack — much faster than per-index Python loop.
        imgs = []
        labels = []
        for i in idx.tolist():
            img, label = ds[i]
            imgs.append(img)
            labels.append(label)
        x = torch.stack(imgs, dim=0).view(len(imgs), -1).numpy().astype(np.float32)
        y = np.asarray(labels, dtype=np.int64)
        return x, y

    return _pack(train_ds, tr_idx) + _pack(test_ds, te_idx)


def _fit_tree(name: str, x_tr, y_tr, x_te, y_te, seed: int) -> dict:
    from sklearn.metrics import accuracy_score, log_loss

    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(x_tr, y_tr)
    elif name == "lightgbm":
        from lightgbm import LGBMClassifier

        model = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            verbosity=-1,
        )
        model.fit(x_tr, y_tr)
    elif name == "xgboost":
        from xgboost import XGBClassifier

        # Colab ships recent xgboost; keep kwargs compatible with 1.7–3.x.
        kwargs = dict(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=-1,
            tree_method="hist",
            verbosity=0,
        )
        try:
            model = XGBClassifier(**kwargs)
        except TypeError:
            kwargs.pop("verbosity", None)
            model = XGBClassifier(**kwargs)
        model.fit(x_tr, y_tr)
    else:
        raise KeyError(name)

    probabilities = np.asarray(model.predict_proba(x_te), dtype=np.float64)
    probabilities = np.clip(probabilities, 1e-15, 1.0)
    probabilities /= probabilities.sum(axis=1, keepdims=True)
    classes = np.asarray(model.classes_)
    pred = classes[probabilities.argmax(axis=1)]
    acc = float(accuracy_score(y_te, pred))
    loss = float(log_loss(y_te, probabilities, labels=classes))
    return {"accuracy": acc, "loss": loss}


class TabularMLP(nn.Module):
    def __init__(self, d_in: int, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def _fit_nn(
    method: str,
    x_tr,
    y_tr,
    x_te,
    y_te,
    lr: float,
    seed: int,
    epochs: int = 20,
    batch_size: int = 256,
) -> dict:
    device = _device()
    torch.manual_seed(seed)
    n_classes = int(max(y_tr.max(), y_te.max()) + 1)
    model = TabularMLP(x_tr.shape[1], n_classes).to(device)
    optimizer = make_optimizer(method, model, lr)
    ystar = is_ystar(optimizer)
    criterion = nn.CrossEntropyLoss()
    train = DataLoader(
        TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    initial = None
    for _ in range(epochs):
        model.train()
        for xb, yb in train:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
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
                return {"survived": False, "reason": "failed_rule"}
            if ystar:
                xb_b, yb_b = xb, yb
                optimizer.set_closure(
                    lambda: criterion(model(xb_b), yb_b)
                )
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(x_te).to(device))
        if not torch.isfinite(logits).all():
            return {"survived": False, "reason": "nonfinite_eval"}
        pred = logits.argmax(dim=1).cpu().numpy()
        loss = float(
            criterion(logits, torch.from_numpy(y_te).to(device)).detach()
        )
    acc = float((pred == y_te).mean())
    return {"survived": True, "accuracy": acc, "loss": loss}


def run_tabular_trial(
    method: str,
    task: str,
    seed: int,
    lr: float = 0.01,
    data_root: str = "./data",
    quick: bool = False,
) -> dict:
    t0 = time.perf_counter()
    try:
        if task == "tabular_synthetic":
            x_tr, y_tr, x_te, y_te = make_synthetic_tabular(
                seed, n=1500 if quick else 4000
            )
        elif task == "tabular_fashion":
            x_tr, y_tr, x_te, y_te = make_fashion_tabular(
                seed,
                data_root=data_root,
                max_train=2048 if quick else 12000,
                max_test=512 if quick else 4000,
            )
        else:
            raise KeyError(task)

        if method in TABULAR_TREE_METHODS:
            metrics = _fit_tree(method, x_tr, y_tr, x_te, y_te, seed)
            return {
                "method": method,
                "task": task,
                "lr": None,
                "seed": seed,
                "survived": True,
                "metric_name": "accuracy",
                "metric": metrics["accuracy"],
                "metric_higher_is_better": True,
                "metrics": metrics,
                "ortherr": 0.0,
                "wall_s": time.perf_counter() - t0,
                "algorithm_class": "tree",
            }

        epochs = 3 if quick else 20
        metrics = _fit_nn(
            method, x_tr, y_tr, x_te, y_te, lr=lr, seed=seed, epochs=epochs
        )
        if not metrics.get("survived", True):
            return {
                "method": method,
                "task": task,
                "lr": lr,
                "seed": seed,
                "survived": False,
                "reason": metrics.get("reason", "fail"),
                "wall_s": time.perf_counter() - t0,
                "algorithm_class": "neural",
            }
        return {
            "method": method,
            "task": task,
            "lr": lr,
            "seed": seed,
            "survived": True,
            "metric_name": "accuracy",
            "metric": metrics["accuracy"],
            "metric_higher_is_better": True,
            "metrics": {
                "accuracy": metrics["accuracy"],
                "loss": metrics["loss"],
            },
            "ortherr": 0.0,
            "wall_s": time.perf_counter() - t0,
            "epochs": epochs,
            "algorithm_class": "neural",
        }
    except Exception as exc:
        return {
            "method": method,
            "task": task,
            "lr": lr,
            "seed": seed,
            "survived": False,
            "reason": f"exception:{type(exc).__name__}:{exc}",
            "trace": traceback.format_exc(limit=5),
            "wall_s": time.perf_counter() - t0,
        }


def run_tabular_suite(
    methods=TABULAR_METHODS,
    tasks=("tabular_synthetic", "tabular_fashion"),
    seeds=SEEDS8,
    lrs=(0.01, 0.05),
    quick: bool = False,
    data_root: str = "./data",
    jsonl: Path | None = None,
):
    status = check_tabular_imports(methods)
    print(f"tabular imports: {status}", flush=True)
    rows = []
    for task in tasks:
        for method in methods:
            # Trees ignore lr; NN methods sweep a short grid.
            method_lrs = (None,) if method in TABULAR_TREE_METHODS else lrs
            for lr in method_lrs:
                for seed in seeds:
                    row = run_tabular_trial(
                        method=method,
                        task=task,
                        seed=seed,
                        lr=0.01 if lr is None else lr,
                        data_root=data_root,
                        quick=quick,
                    )
                    if lr is None:
                        row["lr"] = None
                    rows.append(row)
                    status = "ok" if row["survived"] else row.get("reason", "fail")
                    metric = row.get("metric")
                    metric_s = (
                        f"{metric:.4f}" if isinstance(metric, float) else "n/a"
                    )
                    lr_s = "n/a" if row.get("lr") is None else f"{row['lr']:g}"
                    print(
                        f"  {method:<16} {task:<20} lr={lr_s:<8} seed={seed} "
                        f"{status:<16} metric={metric_s}",
                        flush=True,
                    )
                    if jsonl is not None:
                        jsonl.parent.mkdir(parents=True, exist_ok=True)
                        with open(jsonl, "a", encoding="utf-8") as f:
                            f.write(json.dumps(row) + "\n")
    return rows
