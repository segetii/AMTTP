"""
Colab / local bench: predictive friction vs other optimisers.

The method is NOT clipping.  Clip rows are a *control*: if clip survives
and Geo* dies (or vice versa), they are different mechanisms.

  Competitors:  SGD, Adam, RMSProp, YStar, YStarRC, GeoAdam, GeoSGD
  Control only: SGD+clip, Adam+clip  (‖g‖ rescaling, not ahead-detection)

Geo* / Y*:  detect geometric discrepancy from a lagged reference,
            apply friction γ to F, THEN step.  γ can rise while ‖g‖
            is still moderate — that lead is the claim.

Two tasks:
  LinearModel  — convex; friction SHOULD stay idle (mean γ ≈ 0)
  DeepMLP      — non-convex; friction MAY activate at high lr

No 120-step warmup.  Matched lr grid.

Usage (Colab):
  upload geo_controller.py, ystar_rcfix.py, this file
  !python bench_geo_colab.py
"""
from __future__ import annotations

import math
import os
import sys
import warnings

import numpy as np
import torch
import torch.nn as nn

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from geo_controller import GeoController
from ystar_rcfix import YStarRC

try:
    import importlib.util
    _p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ystar.py")
    if os.path.isfile(_p):
        spec = importlib.util.spec_from_file_location("ystar", _p)
        ys = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ys)
        YStar = ys.YStar
    else:
        YStar = None
except Exception:
    YStar = None

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"device: {DEVICE}")


def blown(loss, init, gn=None):
    if not math.isfinite(loss):
        return True
    if init and init > 1e-6 and loss > 10.0 * init:
        return True
    if gn is not None and (not math.isfinite(gn) or gn > 1e7):
        return True
    return False


def make_data(seed, kind="mlp"):
    g = torch.Generator().manual_seed(seed)
    X = torch.randn(1800, 30, generator=g)
    w = torch.randn(30, 1, generator=g)
    y = (X @ w).squeeze(-1) + 0.3 * torch.randn(1800, generator=g)
    return X, y, kind


def make_model(kind):
    if kind == "linear":
        return nn.Linear(30, 1)
    return nn.Sequential(
        nn.Linear(30, 256), nn.ReLU(),
        nn.Linear(256, 256), nn.ReLU(),
        nn.Linear(256, 1),
    )


def make_opt(name, model, lr):
    P = list(model.parameters())
    if name == "SGD":
        return torch.optim.SGD(P, lr=lr)
    if name == "SGD+clip":
        return ("clip", torch.optim.SGD(P, lr=lr, momentum=0.9), 1.0)
    if name == "Adam":
        return torch.optim.Adam(P, lr=lr)
    if name == "RMSProp":
        return torch.optim.RMSprop(P, lr=lr)
    if name == "Adam+clip":
        return ("clip", torch.optim.Adam(P, lr=lr), 1.0)
    if name == "YStar" and YStar is not None:
        return YStar(P, lr=lr, internal_warmup=False)
    if name == "YStarRC":
        return YStarRC(P, lr=lr)
    if name == "GeoAdam":
        return GeoController(P, base="adam", lr=lr)
    if name == "GeoSGD":
        return GeoController(P, base="sgd", lr=lr)
    raise KeyError(name)


def run(name, lr, seed, kind="mlp", epochs=14):
    torch.manual_seed(seed)
    X, y, _ = make_data(seed, kind)
    ntr = 1440
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X[:ntr], y[:ntr]),
        batch_size=128, shuffle=True,
    )
    m = make_model(kind)
    crit = nn.MSELoss()
    o = make_opt(name, m, lr)
    init = None
    u_hist = []
    g_hist = []
    gn_hist = []
    for _ in range(epochs):
        for xb, yb in dl:
            pred = m(xb).squeeze(-1)
            loss = crit(pred, yb)
            lv = float(loss.item())
            if init is None and math.isfinite(lv):
                init = lv
            if blown(lv, init):
                return None
            if isinstance(o, tuple):
                _, opt, maxn = o
                opt.zero_grad(); loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(m.parameters(), maxn)
                if blown(lv, init, float(gn)):
                    return None
                opt.step()
            else:
                o.zero_grad(); loss.backward()
                grads = [p.grad.reshape(-1) for p in m.parameters() if p.grad is not None]
                gn = float(torch.cat(grads).norm()) if grads else 0.0
                if blown(lv, init, gn):
                    return None
                o.step()
                if hasattr(o, "u"):
                    u_hist.append(float(o.u))
                    g_hist.append(float(getattr(o, "gamma", 1.0 - o.u)))
                    gn_hist.append(float(getattr(o, "gnorm", gn)))
    m.eval()
    with torch.no_grad():
        p = m(X[ntr:]).squeeze(-1)
        if not torch.isfinite(p).all():
            return None
        yt = y[ntr:]
        r2 = 1.0 - float(((yt - p) ** 2).sum()) / float(((yt - yt.mean()) ** 2).sum())
        lead = 0
        if g_hist and gn_hist:
            g_arr = np.array(g_hist)
            n_arr = np.array(gn_hist)
            med_n = float(np.median(n_arr[n_arr > 0])) if np.any(n_arr > 0) else 1.0
            ig = int(np.argmax(g_arr > 0.05)) if np.any(g_arr > 0.05) else -1
            inorm = int(np.argmax(n_arr > 10.0 * med_n)) if np.any(n_arr > 10.0 * med_n) else -1
            if ig >= 0 and inorm >= 0:
                lead = inorm - ig
        return dict(
            loss=float(crit(p, yt)),
            r2=r2,
            u_mean=float(np.mean(u_hist)) if u_hist else 1.0,
            u_min=float(np.min(u_hist)) if u_hist else 1.0,
            gamma_mean=float(np.mean(g_hist)) if g_hist else 0.0,
            gamma_max=float(np.max(g_hist)) if g_hist else 0.0,
            lead=lead,
        )


# clip rows are a control, not the method under test
OPTS = ["SGD", "Adam", "RMSProp", "YStarRC", "GeoAdam", "GeoSGD",
        "SGD+clip", "Adam+clip"]
if YStar is not None:
    OPTS.insert(3, "YStar")
LRS = [1e-3, 1e-2, 0.05, 0.2, 0.5]
SEEDS = [0, 1, 2]


def sweep(kind):
    print(f"\n======== {kind}  (no warmup, {len(SEEDS)} seeds) ========")
    print(f"{'opt':<10}{'lr':>8}{'fail':>6}{'loss':>10}{'R2':>9}"
          f"{'γ_mean':>8}{'γ_max':>8}{'lead':>7}")
    for lr in LRS:
        for name in OPTS:
            rs = [run(name, lr, s, kind=kind) for s in SEEDS]
            ok = [r for r in rs if r is not None]
            nb = len(rs) - len(ok)
            if ok:
                print(f"{name:<10}{lr:>8g}{nb:>3}/3"
                      f"{np.median([r['loss'] for r in ok]):>10.4f}"
                      f"{np.median([r['r2'] for r in ok]):>9.4f}"
                      f"{np.median([r['gamma_mean'] for r in ok]):>8.3f}"
                      f"{np.max([r['gamma_max'] for r in ok]):>8.3f}"
                      f"{np.median([r['lead'] for r in ok]):>7.0f}")
            else:
                print(f"{name:<10}{lr:>8g}{nb:>3}/3"
                      f"{'n/a':>10}{'n/a':>9}{'n/a':>8}{'n/a':>8}{'n/a':>7}")


if __name__ == "__main__":
    sweep("linear")
    sweep("mlp")
    print("\nγ is friction (0 = idle).  clip rows are a control, not the method.")
    print("lead > 0: γ crossed 0.05 before ‖g‖ jumped 10× median — ahead detection.")
    print("On linear, γ_mean≈0 means the controller stayed out of the way.")
