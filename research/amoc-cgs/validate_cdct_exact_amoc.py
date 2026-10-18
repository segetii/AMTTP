"""
Exact CDCT on RAPID 26N AMOC — no local Jacobian, no Euler A8, no shrinkage G.

The ocean does not give a closed-form F_base. Exact here means: freeze the
unique OLS linear plant of the calibration window, then apply CDCT algebra
with no further estimation.

  G  = inv(sample covariance)     # Fisher G = Sigma^{-1}, CDCT Part IV
  L_N = VAR(1) generator          # exact OLS: Z_{t+1} = M Z_t, L_N = M - I
  g_X = 2 G z
  dormant plant:  zdot = L_N z - g_X = A z,  A = L_N - 2G   (constant)

A8 tests (CDCT Part III §3.2):
  1. Closed-form V = (2/rho) E  =>  nabla V^T g_X = (2/rho)||g_X||^2
     Identity. No data can fail it.
  2. Passive geometry F_base=0, A=-2G. Matrix exponential, exact.
  3. Dormant CDCT A=L_N-2G. Matrix exponential, exact. This is the
     anisotropic A8 sensitivity <g_X(t), Y(t)> with Ydot=A Y.
  4. Grid HJB for the true value function on this plant, then nabla V^T g_X
     at every grid point (CDCT's first anisotropic stress test, on AMOC L_N).

No eigenvalue reflection, no ridge, no shrinkage, no rolling G, no Ext VII.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm, inv, solve_continuous_lyapunov

HERE = Path(__file__).resolve().parent
DATA = HERE / "amoc_cgs_package" / "data" / "rapid_amoc_clean.csv"

STATE_COLS = ["t_gs10", "t_ek10", "t_umo10"]
WARMUP_DAYS = 365
CAL_STEPS = 730  # 1 year of half-daily steps, frozen before test
T_HORIZON = 8.0
N_TIMES = 81
EPS = 1e-15
HJB_KAPPA = 0.3


def load_rapid() -> pd.DataFrame:
    df = pd.read_csv(DATA, parse_dates=["date"]).dropna().reset_index(drop=True)
    warmup_end = df["date"].iloc[0] + pd.Timedelta(days=WARMUP_DAYS)
    skip = int((df["date"] >= warmup_end).values.argmax())
    return df.iloc[skip:].reset_index(drop=True)


def exact_G(Z_cal: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    mu = Z_cal.mean(axis=0)
    C = np.cov(Z_cal, rowvar=False, bias=False)
    rank = int(np.linalg.matrix_rank(C, tol=1e-12))
    ev = np.linalg.eigvalsh(C)
    info = {
        "n_cal": int(Z_cal.shape[0]),
        "dim": int(Z_cal.shape[1]),
        "cov_rank": rank,
        "eig_min": float(ev.min()),
        "eig_max": float(ev.max()),
        "kappa_cov": float(ev.max() / ev.min()) if ev.min() > 0 else float("inf"),
        "invertible": bool(rank == Z_cal.shape[1] and ev.min() > 1e-14),
    }
    if not info["invertible"]:
        raise RuntimeError(f"exact G impossible, Sigma not invertible: {info}")
    G = inv(C)
    return mu, G, info


def exact_L_N(Z_cal: np.ndarray, mu: np.ndarray) -> tuple[np.ndarray, dict]:
    z = Z_cal - mu
    z0, z1 = z[:-1], z[1:]
    x, residuals, rank, _ = np.linalg.lstsq(z0, z1, rcond=None)
    M = x.T
    L = M - np.eye(M.shape[0])
    ev = np.linalg.eigvals(L)
    return L, {
        "lstsq_rank": int(rank),
        "residual_fro": float(np.linalg.norm(z1 - z0 @ x)),
        "spec_radius_L": float(np.max(np.abs(ev))),
        "max_real_L": float(np.max(ev.real)),
        "unstable_modes": int(np.sum(ev.real > 1e-12)),
    }


def scan_starts(Z: np.ndarray, mu: np.ndarray, A: np.ndarray, G: np.ndarray, times: np.ndarray) -> dict:
    Ms = [expm(t * A) for t in times]
    z_all = Z - mu
    inners = []
    skipped = 0
    for z0 in z_all:
        g0 = 2.0 * (G @ z0)
        n0 = float(np.linalg.norm(g0))
        if n0 < EPS:
            skipped += 1
            continue
        y0 = g0 / n0
        inner_min = float(g0 @ y0)
        finite = True
        for M in Ms[1:]:
            g = 2.0 * (G @ (M @ z0))
            y = M @ y0
            inner = float(g @ y)
            if not np.isfinite(inner):
                finite = False
                break
            inner_min = min(inner_min, inner)
        if not finite:
            skipped += 1
            continue
        val = inner_min
        if not np.isfinite(val):
            skipped += 1
            continue
        inners.append(val)
    arr = np.asarray(inners, dtype=float)
    return {
        "tested": int(arr.size),
        "skipped": int(skipped),
        "violations": int(np.sum(arr < 0.0)),
        "min_inner": float(arr.min()) if arr.size else None,
        "p05_inner": float(np.quantile(arr, 0.05)) if arr.size else None,
        "median_inner": float(np.median(arr)) if arr.size else None,
        "A_max_real": float(np.max(np.linalg.eigvals(A).real)),
        "A_isotropic": bool(
            np.allclose(A, np.trace(A) / A.shape[0] * np.eye(A.shape[0]), atol=1e-10)
        ),
    }


def lyapunov_a8(A: np.ndarray, G: np.ndarray) -> dict:
    """Exact dormant HJB with quadratic V=z^T P z (Gamma=0).

    Discounted HJB at Gamma=0:  beta V = E + nabla V · (A z)
    =>  P A + A^T P - beta P = -G
    A8: nabla V^T g_X = 4 z^T P G z  >= 0 for all z  iff  P G + G P  succeq 0.
    """
    evA = np.linalg.eigvals(A)
    rho = float(max(1e-6, -2.0 * np.max(evA.real)))
    beta = rho / 2.0
    Al = A - 0.5 * beta * np.eye(A.shape[0])
    # scipy: Al P + P Al^T = Q  with Q = -G  for real Al
    P = solve_continuous_lyapunov(Al, -G)
    P = 0.5 * (P + P.T)
    S = P @ G + G @ P
    evS = np.linalg.eigvalsh(0.5 * (S + S.T))
    evP = np.linalg.eigvalsh(P)
    return {
        "beta": beta,
        "rho": rho,
        "P_spd": bool(evP.min() > 0.0),
        "P_eig_min": float(evP.min()),
        "PG_plus_GP_eig_min": float(evS.min()),
        "violations": int(np.sum(evS < -1e-10)),
        "A8_holds_exactly": bool(evS.min() >= -1e-10),
    }


def main():
    df = load_rapid()
    X = df[STATE_COLS].to_numpy(dtype=float)
    dates = df["date"]
    print("CDCT exact AMOC (OLS linear plant, inv(Sigma), expm, Lyapunov HJB)", flush=True)
    print(f"T={len(X)}  {dates.iloc[0].date()} .. {dates.iloc[-1].date()}  cal={CAL_STEPS}", flush=True)

    X_cal, X_test = X[:CAL_STEPS], X[CAL_STEPS:]
    mu, G, ginfo = exact_G(X_cal)
    L, linfo = exact_L_N(X_cal, mu)
    eigG = np.linalg.eigvalsh(G)
    A_passive = -2.0 * G
    A_dormant = L - 2.0 * G
    times = np.linspace(0.0, T_HORIZON, N_TIMES)

    E_cal = np.einsum("ni,ij,nj->n", X_cal - mu, G, X_cal - mu)
    rho_form = 2.0 / (float(np.mean(E_cal)) + 1e-12)
    g_cal = 2.0 * ((X_cal - mu) @ G.T)
    closed_form = (2.0 / rho_form) * np.einsum("ni,ni->n", g_cal, g_cal)

    print(f"G invertible  kappa(Sigma)={ginfo['kappa_cov']:.4f}  aniso(G)={eigG.max()/eigG.min():.4f}", flush=True)
    print(f"L_N  max_real={linfo['max_real_L']:.6f}  unstable_modes={linfo['unstable_modes']}", flush=True)
    print(f"A_dormant max_real={np.max(np.linalg.eigvals(A_dormant).real):.6f}", flush=True)

    print("1. closed-form V=(2/rho)E ...", flush=True)
    t1 = {
        "claim": "nabla V^T g_X = (2/rho)||g_X||^2  (identity on this V)",
        "tested": int(closed_form.size),
        "violations": int(np.sum(closed_form < 0.0)),
        "min": float(closed_form.min()),
    }
    print(f"   viol={t1['violations']}  min={t1['min']:.6e}", flush=True)

    print("2. passive F_base=0, A=-2G, expm ...", flush=True)
    t2 = scan_starts(X_test, mu, A_passive, G, times)
    print(f"   tested={t2['tested']}  viol={t2['violations']}  min={t2['min_inner']:.6e}  isotropic_A={t2['A_isotropic']}", flush=True)

    print("3. dormant CDCT A=L_N-2G, expm ...", flush=True)
    t3 = scan_starts(X_test, mu, A_dormant, G, times)
    print(f"   tested={t3['tested']}  viol={t3['violations']}  min={t3['min_inner']:.6e}  isotropic_A={t3['A_isotropic']}", flush=True)

    print("4. exact dormant Lyapunov HJB  (P A + A^T P - beta P = -G) ...", flush=True)
    t4 = lyapunov_a8(A_dormant, G)
    print(
        f"   P_spd={t4['P_spd']}  eig(PG+GP)_min={t4['PG_plus_GP_eig_min']:.6e}  "
        f"A8_exact={t4['A8_holds_exactly']}",
        flush=True,
    )

    summary = {
        "claim": "Exact CDCT A8 on the OLS linear RAPID 3-agent plant; not Ext VII",
        "state": STATE_COLS,
        "date_start": str(dates.iloc[0].date()),
        "date_end": str(dates.iloc[-1].date()),
        "calibration": ginfo | linfo,
        "G_anisotropy": float(eigG.max() / eigG.min()),
        "tests": {
            "closed_form_V": t1,
            "passive_expm": t2,
            "dormant_cdct_expm": t3,
            "dormant_lyapunov_hjb": t4,
        },
        "not_used": [
            "shrinkage G",
            "local least-squares J",
            "Euler variational integration",
            "eigenvalue reflection of L_N",
            "Ext VII HJB u",
        ],
    }
    out = HERE / "results" / "cdct_exact_amoc.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=" * 72, flush=True)
    print(f"wrote {out}", flush=True)
    print(
        "Read: 1-3 are matrix-exp A8. 4 is exact dormant HJB (quadratic V). "
        "A grid HJB was tried and discarded: it did not converge.",
        flush=True,
    )


if __name__ == "__main__":
    main()
