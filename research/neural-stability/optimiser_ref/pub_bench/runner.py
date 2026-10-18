"""Single-trial and sweep runner with JSON logging (GPU-optimised)."""
from __future__ import annotations

import json
import math
import time
import traceback
from pathlib import Path

import torch

from .gpu_util import (
    configure_cuda,
    maybe_channels_last_batch,
    prefer_channels_last,
    use_amp,
)
from .optimizers import is_ystar, make_optimizer
from .registry import SEEDS8, TIER_BUDGET, TIER_BUDGET_QUICK
from .tasks.factory import build_task

import sys

_REF = Path(__file__).resolve().parent.parent
if str(_REF) not in sys.path:
    sys.path.insert(0, str(_REF))

from run_ystar_family_colab import failed  # noqa: E402


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _cheap_grad_norm(model) -> float:
    """One fused norm; avoids building a giant cat list of views."""
    total = None
    for p in model.parameters():
        if p.grad is None:
            continue
        g = p.grad.detach()
        val = g.float().norm(2) ** 2  # type: ignore[operator]
        total = val if total is None else total + val
    if total is None:
        return 0.0
    return float(total.sqrt())


def run_trial(
    method: str,
    task_name: str,
    lr: float,
    seed: int,
    epochs: int,
    batch_size: int,
    data_root: str = "./data",
    task_kwargs: dict | None = None,
) -> dict:
    """Run one (method, task, lr, seed). Returns a result dict; survived=False on fail."""
    configure_cuda()
    device = _device()
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    t0 = time.perf_counter()
    try:
        extra = dict(task_kwargs or {})
        task = build_task(
            task_name,
            seed,
            batch_size=batch_size,
            data_root=data_root,
            **extra,
        )
        model = prefer_channels_last(task.model.to(device), task_name)
        optimizer = make_optimizer(method, model, lr)
        ystar = is_ystar(optimizer)
        criterion = task.criterion
        amp = use_amp(method)
        scaler = None
        if amp and device.type == "cuda":
            try:
                scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (TypeError, AttributeError):
                scaler = torch.cuda.amp.GradScaler(enabled=True)
        initial = None
        orth_max = 0.0
        step_i = 0
        # Full failure probe every N steps to cut host syncs.
        fail_every = 8

        def _autocast():
            if not amp:
                from contextlib import nullcontext

                return nullcontext()
            try:
                return torch.autocast(device_type="cuda", dtype=torch.float16)
            except TypeError:
                return torch.cuda.amp.autocast()

        for _ in range(epochs):
            model.train()
            for xb, yb in task.train_loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                xb = maybe_channels_last_batch(xb, task_name)

                try:
                    optimizer.zero_grad(set_to_none=True)
                except TypeError:
                    optimizer.zero_grad()

                with _autocast():
                    logits = model(xb)
                    if task.name.startswith("synthetic"):
                        loss = criterion(logits.squeeze(-1), yb)
                    else:
                        loss = criterion(logits, yb)

                if amp:
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                else:
                    loss.backward()

                probe = (step_i % fail_every == 0) or (initial is None)
                if probe:
                    value = float(loss.detach())
                    grad_norm = _cheap_grad_norm(model)
                    if initial is None and math.isfinite(value):
                        initial = value
                    if failed(value, initial or value, grad_norm):
                        return {
                            "method": method,
                            "task": task_name,
                            "lr": lr,
                            "seed": seed,
                            "survived": False,
                            "reason": "failed_rule",
                            "wall_s": time.perf_counter() - t0,
                        }
                elif not torch.isfinite(loss.detach()).item():
                    return {
                        "method": method,
                        "task": task_name,
                        "lr": lr,
                        "seed": seed,
                        "survived": False,
                        "reason": "failed_rule",
                        "wall_s": time.perf_counter() - t0,
                    }

                if ystar:
                    xb_b, yb_b = xb, yb

                    def _closure():
                        out = model(xb_b)
                        if task.name.startswith("synthetic"):
                            return criterion(out.squeeze(-1), yb_b)
                        return criterion(out, yb_b)

                    optimizer.set_closure(_closure)

                if amp:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                if ystar:
                    orth = float(getattr(optimizer, "orthogonal_error", 0.0))
                    if orth > orth_max:
                        orth_max = orth
                step_i += 1

        metrics = task.evaluate(model, device)
        if any(
            (isinstance(v, float) and not math.isfinite(v)) for v in metrics.values()
        ):
            return {
                "method": method,
                "task": task_name,
                "lr": lr,
                "seed": seed,
                "survived": False,
                "reason": "nonfinite_eval",
                "wall_s": time.perf_counter() - t0,
            }

        primary = metrics.get(task.metric_name)
        return {
            "method": method,
            "task": task_name,
            "lr": lr,
            "seed": seed,
            "survived": True,
            "metric_name": task.metric_name,
            "metric": float(primary) if primary is not None else None,
            "metric_higher_is_better": task.metric_higher_is_better,
            "metrics": {k: float(v) for k, v in metrics.items()},
            "ortherr": orth_max,
            "wall_s": time.perf_counter() - t0,
            "epochs": epochs,
            "amp": amp,
            "device": str(device),
        }
    except torch.cuda.OutOfMemoryError:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return {
            "method": method,
            "task": task_name,
            "lr": lr,
            "seed": seed,
            "survived": False,
            "reason": "oom",
            "wall_s": time.perf_counter() - t0,
        }
    except Exception as exc:
        return {
            "method": method,
            "task": task_name,
            "lr": lr,
            "seed": seed,
            "survived": False,
            "reason": f"exception:{type(exc).__name__}:{exc}",
            "trace": traceback.format_exc(limit=5),
            "wall_s": time.perf_counter() - t0,
        }


def budget_for(task_name: str, quick: bool = False) -> dict:
    table = TIER_BUDGET_QUICK if quick else TIER_BUDGET
    if task_name not in table:
        raise KeyError(task_name)
    return dict(table[task_name])


def run_cell(
    method: str,
    task_name: str,
    lr: float,
    seeds=SEEDS8,
    quick: bool = False,
    data_root: str = "./data",
) -> list:
    configure_cuda()
    budget = budget_for(task_name, quick=quick)
    epochs = budget.pop("epochs")
    batch_size = budget.pop("batch_size")
    task_kwargs = budget
    rows = []
    for seed in seeds:
        row = run_trial(
            method=method,
            task_name=task_name,
            lr=lr,
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            data_root=data_root,
            task_kwargs=task_kwargs,
        )
        rows.append(row)
        status = "ok" if row["survived"] else row.get("reason", "fail")
        metric = row.get("metric")
        metric_s = f"{metric:.4f}" if isinstance(metric, float) else "n/a"
        print(
            f"  {method:<18} {task_name:<20} lr={lr:g} seed={seed} "
            f"{status:<16} metric={metric_s}",
            flush=True,
        )
    return rows


def append_jsonl(path: Path, rows: list):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def load_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
