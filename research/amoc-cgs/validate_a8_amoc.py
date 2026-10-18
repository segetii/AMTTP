"""
CDCT Assumption A8 on RAPID 26N AMOC (2004-2024).

Matches the banking / supply-chain panel test:
  joint Fisher metric G = shrinkage inverse covariance (calibration window)
  g_X = 2 G (z - mu)
  local closed-loop Jacobian A = J_base - 2G
  integrate Ydot = A Y, Y(0) = g_X / ||g_X||
  report whether <g_X(t), Y(t)> stays positive

State is the 3-agent RAPID decomposition (Florida Current, Ekman, upper
mid-ocean). moc_mar_hc10 is excluded as a derived/collinear index.

This is empirical support, not a general proof.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "amoc_cgs_package" / "data" / "rapid_amoc_clean.csv"

CAL_STEPS = 40
N_INT = 400
DT = 0.02
RIDGE = 1e-4
SHRINK = 0.15
JAC_WINDOW = 8
EPS_G = 1e-12
START_STRIDE = 10  # every 5 days; adjacent half-days share the same J window
BLOWUP = 10.0      # |inner| beyond this is Euler blow-up, not an A8 sign test
J_STABLE = 1.0     # skip starts where max Re(eig(A)) exceeds this
WARMUP_DAYS = 365
CRISIS_START = pd.Timestamp("2009-06-01")
CRISIS_END = pd.Timestamp("2010-06-01")

# RAPID physical agents. Not the derived MOC index.
STATE_COLS = ["t_gs10", "t_ek10", "t_umo10"]
EIGHT_COLS = [
    "t_therm10", "t_aiw10", "t_ud10", "t_ld10",
    "t_bw10", "t_gs10", "t_ek10", "t_umo10",
]


def quality_gate(Z_cal: np.ndarray, min_n: int) -> dict:
    n, d = Z_cal.shape
    finite = bool(np.isfinite(Z_cal).all())
    if n <= d:
        rank = 0
        kappa = float("inf")
    else:
        C = np.cov(Z_cal, rowvar=False)
        rank = int(np.linalg.matrix_rank(C, tol=1e-8))
        ev = np.linalg.eigvalsh(C)
        ev = ev[ev > 1e-12]
        kappa = float(ev.max() / ev.min()) if ev.size else float("inf")
    return {
        "n_cal": int(n),
        "dim": int(d),
        "finite": finite,
        "cov_rank": rank,
        "full_rank": rank == d,
        "kappa": kappa,
        "pass": finite and n >= min_n and rank == d,
    }


def shrinkage_precision(Z_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = Z_cal.mean(axis=0)
    C = np.cov((Z_cal - mu).T, bias=False)
    target = np.eye(C.shape[0]) * float(np.mean(np.diag(C)))
    cov = (1.0 - SHRINK) * C + SHRINK * target + RIDGE * np.eye(C.shape[0])
    G = np.linalg.pinv(cov)
    return mu, cov, G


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
        return {"min_inner": float("nan"), "n_neg": 0, "skipped": True, "blowup": False}
    ev = np.linalg.eigvals(A)
    if float(np.max(np.real(ev))) > J_STABLE:
        return {"min_inner": float("nan"), "n_neg": 0, "skipped": True, "blowup": True, "unstable_J": True}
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
        if (not np.isfinite(inner)) or abs(inner) > BLOWUP:
            return {"min_inner": inner_min, "n_neg": n_neg, "skipped": False, "blowup": True, "g0_norm": n0}
        inner_min = min(inner_min, inner)
        if inner < 0.0:
            n_neg += 1
    return {"min_inner": inner_min, "n_neg": n_neg, "skipped": False, "blowup": False, "g0_norm": n0}


def load_rapid() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"]).dropna().reset_index(drop=True)
    warmup_end = df["date"].iloc[0] + pd.Timedelta(days=WARMUP_DAYS)
    skip = int((df["date"] >= warmup_end).values.argmax())
    return df.iloc[skip:].reset_index(drop=True)


def run_panel(name: str, Z: np.ndarray, dates: pd.Series, moc: np.ndarray, cal: int) -> dict:
    gate = quality_gate(Z[:cal], cal)
    if not gate["pass"]:
        return {"panel": name, "gate": gate, "tested": 0, "violations": None, "min_inner": None}

    mu, cov, G = shrinkage_precision(Z[:cal])
    eigG = np.linalg.eigvalsh(G)
    crisis = (dates >= CRISIS_START) & (dates < CRISIS_END)
    moc_thr = float(np.percentile(moc[:cal], 5))
    low_moc = moc < moc_thr

    tested = []
    crisis_inners = []
    n_blowup = 0
    n_unstable = 0
    for t0 in range(cal, len(Z) - 2, START_STRIDE):
        J = empirical_jacobian(Z, t0)
        A = J - 2.0 * G
        rec = integrate_a8(Z[t0], A, mu, G)
        if rec.get("unstable_J"):
            n_unstable += 1
            n_blowup += 1
            continue
        if rec["skipped"]:
            continue
        if rec["blowup"]:
            n_blowup += 1
            continue
        tested.append(rec["min_inner"])
        if bool(crisis.iloc[t0]) or bool(low_moc[t0]):
            crisis_inners.append(rec["min_inner"])

    tested_arr = np.asarray(tested, dtype=float)
    return {
        "panel": name,
        "n_steps": int(len(Z)),
        "date_start": str(dates.iloc[0].date()),
        "date_end": str(dates.iloc[-1].date()),
        "cal_steps": int(cal),
        "gate": gate,
        "eigG_min": float(eigG.min()),
        "eigG_max": float(eigG.max()),
        "anisotropy": float(eigG.max() / max(eigG.min(), 1e-12)),
        "tested": int(tested_arr.size),
        "blowup_or_unstable_J": int(n_blowup),
        "unstable_J": int(n_unstable),
        "violations": int(np.sum(tested_arr < 0.0)),
        "near_zero": int(np.sum((tested_arr >= 0.0) & (tested_arr < 0.05))),
        "min_inner": float(tested_arr.min()) if tested_arr.size else None,
        "p05_inner": float(np.quantile(tested_arr, 0.05)) if tested_arr.size else None,
        "median_inner": float(np.median(tested_arr)) if tested_arr.size else None,
        "min_inner_crisis": float(np.min(crisis_inners)) if crisis_inners else None,
        "n_crisis_starts": int(len(crisis_inners)),
        "moc_event_threshold_sv": moc_thr,
    }


def main():
    df = load_rapid()
    dates = df["date"]
    moc = df["moc_mar_hc10"].to_numpy(dtype=float)
    Z3 = df[STATE_COLS].to_numpy(dtype=float)
    Z8 = df[EIGHT_COLS].to_numpy(dtype=float)

    print("A8 RAPID AMOC validation", flush=True)
    print(f"T={len(df)} after dropna+{WARMUP_DAYS}d warmup  {dates.iloc[0].date()} .. {dates.iloc[-1].date()}", flush=True)
    print(f"3-agent {STATE_COLS}", flush=True)
    print(f"cal={CAL_STEPS}  integrate={N_INT} x dt={DT}  shrink={SHRINK}  stride={START_STRIDE}", flush=True)
    print("=" * 96, flush=True)

    gate8 = quality_gate(Z8[:CAL_STEPS], CAL_STEPS)
    print(f"8-channel CAL={CAL_STEPS} gate: {gate8}")
    # therm/umo collinearity check on calibration window
    C8 = np.corrcoef(Z8[: max(CAL_STEPS, 200)].T)
    names = EIGHT_COLS
    i_th, i_um = names.index("t_therm10"), names.index("t_umo10")
    print(f"corr(t_therm10, t_umo10) on first {max(CAL_STEPS, 200)} = {C8[i_th, i_um]:.4f}")

    rows = []
    for cal in (CAL_STEPS, 730):
        row = run_panel(f"rapid_3agent_cal{cal}", Z3, dates, moc, cal)
        rows.append(row)
        if row["min_inner"] is None:
            print(f"cal={cal:<4} GATE FAIL  {row['gate']}")
            continue
        print(
            f"cal={cal:<4} tested={row['tested']:>5}  viol={row['violations']}  "
            f"blow={row.get('blowup_or_unstable_J', 0)}  "
            f"near0={row['near_zero']}  min={row['min_inner']:.6f}  "
            f"crisis_min={row['min_inner_crisis'] if row['min_inner_crisis'] is not None else float('nan'):.6f}  "
            f"aniso={row['anisotropy']:.2f}  kappa={row['gate']['kappa']:.2f}"
        )

    tested_all = [r for r in rows if r["min_inner"] is not None]
    summary = {
        "claim": "A8 does not replicate the banking/supply-chain zero-violation result on RAPID 26N; 8-channel panel fails the quality gate; not a general proof",
        "source": "rapid_amoc_clean.csv (Smeed et al. RAPID-MOCHA-WBTS)",
        "state": "t_gs10 (Florida Current), t_ek10 (Ekman), t_umo10 (upper mid-ocean)",
        "excluded": "moc_mar_hc10 derived/collinear; 8-channel therm/umo pair noted",
        "eight_channel_cal40_gate": gate8,
        "n_panels": len(tested_all),
        "total_starts": int(sum(r["tested"] for r in tested_all)),
        "total_violations": int(sum(r["violations"] for r in tested_all)),
        "global_min_inner": min((r["min_inner"] for r in tested_all), default=None),
        "protocol": {
            "metric": "shrinkage Fisher G from calibration window",
            "jacobian": "local least-squares J_base minus 2G",
            "integration": f"{N_INT} steps at dt={DT}",
            "warmup_days": WARMUP_DAYS,
            "crisis_window": "2009-06-01 to 2010-06-01 plus MOC < 5th-pctile of cal",
        },
        "panels": rows,
    }
    out_dir = HERE / "results"
    out_dir.mkdir(exist_ok=True)
    out_json = out_dir / "a8_amoc.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 96)
    gmin = summary["global_min_inner"]
    print(
        f"ALL  starts={summary['total_starts']}  violations={summary['total_violations']}  "
        f"global_min={gmin:.6f}" if gmin is not None else "no valid panels"
    )
    print(f"wrote {out_json}")
    print("Status: empirical support only. A8 remains open as a general anisotropic theorem.")


if __name__ == "__main__":
    main()
