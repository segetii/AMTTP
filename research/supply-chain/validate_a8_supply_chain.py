"""
CDCT Assumption A8 on historical supply-chain scenarios.

Matches the banking-panel test:
  joint Fisher metric G = shrinkage inverse covariance (calibration window)
  g_X = 2 G (z - mu)
  local closed-loop Jacobian A = J_base - 2G
  integrate Ẏ = A Y, Y(0) = g_X / ||g_X||
  report whether <g_X(t), Y(t)> stays positive

State is the 3-agent anisotropic panel (inventory, financial health, lead time),
pooled across nodes — the supply-chain analogue of (credit, capital, NPL).

This is empirical support, not a general proof.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from scenarios import ALL_SCENARIOS
from supply_chain_engine import run_simulation

CAL_STEPS = 40
N_INT = 400
DT = 0.02
RIDGE = 1e-4
SHRINK = 0.15
JAC_WINDOW = 8
EPS_G = 1e-12


def quality_gate(Z_cal: np.ndarray) -> dict:
    n, d = Z_cal.shape
    finite = bool(np.isfinite(Z_cal).all())
    rank = int(np.linalg.matrix_rank(np.cov(Z_cal, rowvar=False), tol=1e-8)) if n > d else 0
    return {
        "n_cal": int(n),
        "dim": int(d),
        "finite": finite,
        "cov_rank": rank,
        "full_rank": rank == d,
        "pass": finite and n >= CAL_STEPS and rank == d,
    }


def shrinkage_precision(Z_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = Z_cal.mean(axis=0)
    C = np.cov((Z_cal - mu).T, bias=False)
    target = np.eye(C.shape[0]) * float(np.mean(np.diag(C)))
    cov = (1.0 - SHRINK) * C + SHRINK * target + RIDGE * np.eye(C.shape[0])
    G = np.linalg.pinv(cov)
    return mu, cov, G


def three_agent_panel(X_hist: np.ndarray) -> np.ndarray:
    """inventory, financial_health, lead_time — anisotropic 3-agent state."""
    inventory = X_hist[:, :, 0].mean(axis=1)
    health = X_hist[:, :, 3].mean(axis=1)
    lead_time = X_hist[:, :, 1].mean(axis=1)
    return np.column_stack([inventory, health, lead_time])


def empirical_jacobian(Z: np.ndarray, t0: int, window: int = JAC_WINDOW) -> np.ndarray:
    lo = max(1, t0 - window)
    hi = min(len(Z) - 1, t0 + window)
    if hi - lo < 3:
        lo, hi = max(1, t0 - 3), min(len(Z) - 1, t0 + 3)
    X = Z[lo:hi] - Z[t0]
    Y = Z[lo + 1 : hi + 1] - Z[lo:hi]
    xtx = X.T @ X + RIDGE * np.eye(X.shape[1])
    return np.linalg.pinv(xtx) @ (X.T @ Y)


def g_of(z: np.ndarray, mu: np.ndarray, G: np.ndarray) -> np.ndarray:
    return 2.0 * (G @ (z - mu))


def integrate_a8(z0: np.ndarray, A: np.ndarray, mu: np.ndarray, G: np.ndarray) -> dict:
    g0 = g_of(z0, mu, G)
    n0 = float(np.linalg.norm(g0))
    if n0 < EPS_G:
        return {"min_inner": float("nan"), "n_neg": 0, "skipped": True}
    y = g0 / n0
    z = z0.copy()
    inner_min = float(np.dot(g0, y))
    n_neg = 0
    for _ in range(N_INT):
        z = z + DT * (A @ (z - mu))
        y = y + DT * (A @ y)
        yn = float(np.linalg.norm(y))
        if yn > EPS_G:
            y = y / yn
        g = g_of(z, mu, G)
        inner = float(np.dot(g, y))
        inner_min = min(inner_min, inner)
        if inner < 0.0:
            n_neg += 1
    return {
        "min_inner": inner_min,
        "n_neg": n_neg,
        "skipped": False,
        "g0_norm": n0,
    }


def crisis_mask(n_steps: int, disruptions) -> np.ndarray:
    mask = np.zeros(n_steps, dtype=bool)
    if not disruptions:
        return mask
    for d in disruptions:
        end = min(n_steps, int(d.onset_step + d.duration))
        mask[int(d.onset_step) : end] = True
    return mask


def run_scenario(name: str, builder, n_steps: int = 200) -> dict:
    network, disruptions, meta = builder()
    result = run_simulation(
        network,
        disruptions,
        n_steps=n_steps,
        eta=0.02,
        mode="none",
        seed=42,
        verbose=False,
    )
    Z = three_agent_panel(result["X"])
    gate = quality_gate(Z[:CAL_STEPS])
    if not gate["pass"]:
        return {
            "scenario": name,
            "title": meta.get("name", name),
            "gate": gate,
            "tested": 0,
            "violations": None,
            "min_inner": None,
        }

    mu, cov, G = shrinkage_precision(Z[:CAL_STEPS])
    eigG = np.linalg.eigvalsh(G)
    crisis = crisis_mask(n_steps, disruptions)
    tested = []
    crisis_inners = []
    for t0 in range(CAL_STEPS, n_steps - 2):
        J = empirical_jacobian(Z, t0)
        A = J - 2.0 * G
        rec = integrate_a8(Z[t0], A, mu, G)
        if rec["skipped"]:
            continue
        tested.append(rec["min_inner"])
        if crisis[t0]:
            crisis_inners.append(rec["min_inner"])

    tested_arr = np.asarray(tested, dtype=float)
    return {
        "scenario": name,
        "title": meta.get("name", name),
        "n_nodes": int(len(network.nodes)),
        "n_steps": int(n_steps),
        "n_disruptions": int(len(disruptions)),
        "onset": int(min(d.onset_step for d in disruptions)),
        "gate": gate,
        "eigG_min": float(eigG.min()),
        "eigG_max": float(eigG.max()),
        "anisotropy": float(eigG.max() / max(eigG.min(), 1e-12)),
        "tested": int(tested_arr.size),
        "violations": int(np.sum(tested_arr < 0.0)),
        "near_zero": int(np.sum((tested_arr >= 0.0) & (tested_arr < 0.05))),
        "min_inner": float(tested_arr.min()) if tested_arr.size else None,
        "p05_inner": float(np.quantile(tested_arr, 0.05)) if tested_arr.size else None,
        "median_inner": float(np.median(tested_arr)) if tested_arr.size else None,
        "min_inner_crisis": float(np.min(crisis_inners)) if crisis_inners else None,
        "n_crisis_starts": int(len(crisis_inners)),
        "energy_peak": float(np.max(result["energy"])),
        "cascade_peak": float(np.max(result["cascade_depth"])),
    }


def main():
    rows = []
    print("A8 supply-chain validation (mode=none plant + CDCT restore in the variational ODE)")
    print(f"cal={CAL_STEPS}  integrate={N_INT} x dt={DT}  shrink={SHRINK}")
    print("=" * 96)
    for name, builder in ALL_SCENARIOS.items():
        row = run_scenario(name, builder)
        rows.append(row)
        if row["min_inner"] is None:
            print(f"{name:<28} GATE FAIL  {row['gate']}")
            continue
        print(
            f"{row['scenario']:<28} tested={row['tested']:>3}  "
            f"viol={row['violations']}  near0={row['near_zero']}  "
            f"min={row['min_inner']:.4f}  crisis_min="
            f"{row['min_inner_crisis'] if row['min_inner_crisis'] is not None else float('nan'):.4f}  "
            f"aniso={row['anisotropy']:.2f}"
        )

    tested_all = [r for r in rows if r["min_inner"] is not None]
    total_pts = sum(r["tested"] for r in tested_all)
    total_viol = sum(r["violations"] for r in tested_all)
    global_min = min(r["min_inner"] for r in tested_all) if tested_all else None
    summary = {
        "claim": "A8 empirical support on historical supply-chain scenarios; not a general proof",
        "n_scenarios": len(tested_all),
        "total_starts": total_pts,
        "total_violations": total_viol,
        "global_min_inner": global_min,
        "protocol": {
            "state": "3-agent panel (mean inventory, financial health, lead time)",
            "metric": "shrinkage Fisher G from first 40 steps",
            "jacobian": "local least-squares J_base minus 2G",
            "integration": f"{N_INT} steps at dt={DT}",
            "plant": "mode=none (no adaptive buffer)",
        },
        "scenarios": rows,
    }
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / "a8_supply_chain.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 96)
    print(
        f"ALL  starts={total_pts}  violations={total_viol}  "
        f"global_min={global_min:.4f}" if global_min is not None else "no valid scenarios"
    )
    print(f"wrote {out_json}")
    print(
        "Status: empirical support only. A8 remains open as a general anisotropic theorem."
    )


if __name__ == "__main__":
    main()
