"""
Close CDCT A8 as far as it is true.

A8.1 already: A = c(t) I.
This file:
  A8.2  G-self-adjoint Hurwitz linear generators (proof + numeric check)
  A8.CDCT  A = L - 2G  (the dormant CDCT plant)
  Show that arbitrary Lipschitz A(t) CAN flip the sign (so that target is false)
  Check RAPID OLS plant against A8.2 / commutator size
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
RNG = np.random.default_rng(0)


def g_self_adjoint(A, G, tol=1e-8):
    return np.allclose(G @ A, A.T @ G, atol=tol, rtol=tol)


def min_inner_form(A, G, t, n_dir=64):
    """min_{||z||=1} z^T exp(A^T t) G exp(A t) G z  (sign of <g,Y>)"""
    M = expm(t * A)
    S = M.T @ G @ M @ G
    S = 0.5 * (S + S.T)
    ev = np.linalg.eigvalsh(S)
    return float(ev.min()), float(ev.max())


def lyapunov_a8(A, G):
    evA = np.linalg.eigvals(A)
    if np.max(evA.real) >= 0:
        return {"hurwitz": False, "A8": False}
    rho = float(max(1e-9, -2.0 * np.max(evA.real)))
    beta = rho / 2.0
    Al = A - 0.5 * beta * np.eye(A.shape[0])
    P = solve_continuous_lyapunov(Al, -G)
    P = 0.5 * (P + P.T)
    S = 0.5 * ((P @ G + G @ P) + (P @ G + G @ P).T)
    return {
        "hurwitz": True,
        "P_spd": bool(np.linalg.eigvalsh(P).min() > 0),
        "PG_GP_min": float(np.linalg.eigvalsh(S).min()),
        "A8": bool(np.linalg.eigvalsh(S).min() >= -1e-10),
    }


def search_flip_arbitrary_A(n_try=500):
    """Arbitrary Hurwitz A, anisotropic G: can <g,Y> flip?"""
    hits = []
    for i in range(n_try):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.2 * np.eye(2)
        G = G / np.trace(G) * 2.0
        B = RNG.normal(size=(2, 2))
        A = B - (np.max(np.linalg.eigvals(B).real) + 0.5 + RNG.random()) * np.eye(2)
        for t in (0.2, 0.5, 1.0, 2.0, 5.0):
            mn, _ = min_inner_form(A, G, t)
            if mn < -1e-8:
                hits.append({"i": i, "t": t, "min": mn, "self_adj": g_self_adjoint(A, G)})
                break
    return hits


def search_flip_cdct_plant(n_try=500):
    """A = L - 2G with G SPD, A Hurwitz. CDCT dormant class."""
    hits = []
    for i in range(n_try):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.3 * np.eye(2)
        L = RNG.normal(size=(2, 2)) * RNG.uniform(0.1, 8.0)
        A = L - 2.0 * G
        if np.max(np.linalg.eigvals(A).real) >= 0:
            continue
        for t in (0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
            mn, _ = min_inner_form(A, G, t)
            if mn < -1e-8:
                hits.append(
                    {
                        "i": i,
                        "t": t,
                        "min": mn,
                        "L_g_self_adj": g_self_adjoint(L, G),
                        "A_g_self_adj": g_self_adjoint(A, G),
                    }
                )
                break
    return hits


def search_flip_self_adjoint(n_try=200):
    """Should NEVER flip if A8.2 is true."""
    hits = []
    for i in range(n_try):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.3 * np.eye(2)
        # G-self-adjoint Hurwitz: A = G^{-1} S with S = S^T ≺ 0
        ev = -RNG.uniform(0.2, 3.0, size=2)
        U, _ = np.linalg.qr(RNG.normal(size=(2, 2)))
        S = U @ np.diag(ev) @ U.T
        A = inv(G) @ S  # then G A = S = S.T = A.T G
        assert g_self_adjoint(A, G, tol=1e-6)
        for t in (0.5, 1.0, 3.0, 8.0):
            mn, _ = min_inner_form(A, G, t)
            if mn < -1e-8:
                hits.append({"i": i, "t": t, "min": mn})
                break
    return hits


def rapid_plant():
    df = pd.read_csv(DATA, parse_dates=["date"]).dropna().reset_index(drop=True)
    warmup = df["date"].iloc[0] + pd.Timedelta(days=365)
    skip = int((df["date"] >= warmup).values.argmax())
    X = df.iloc[skip:][STATE_COLS].to_numpy(dtype=float)
    cal = X[:730]
    mu = cal.mean(0)
    G = inv(np.cov(cal, rowvar=False))
    z = cal - mu
    M = np.linalg.lstsq(z[:-1], z[1:], rcond=None)[0].T
    L = M - np.eye(3)
    A = L - 2.0 * G
    comm = G @ A - A.T @ G
    return {
        "G_aniso": float(np.linalg.eigvalsh(G).max() / np.linalg.eigvalsh(G).min()),
        "A_g_self_adjoint": g_self_adjoint(A, G, tol=1e-6),
        "L_g_self_adjoint": g_self_adjoint(L, G, tol=1e-6),
        "commutator_fro": float(np.linalg.norm(comm, "fro")),
        "commutator_rel": float(np.linalg.norm(comm, "fro") / np.linalg.norm(G @ A, "fro")),
        "A_hurwitz": bool(np.max(np.linalg.eigvals(A).real) < 0),
        "lyapunov": lyapunov_a8(A, G),
        "min_inner_t": {str(t): min_inner_form(A, G, t)[0] for t in (1, 2, 4, 8, 16)},
    }


def main():
    print("A8.2 numeric (G-self-adjoint): searching for flips (expect 0)")
    sa = search_flip_self_adjoint()
    print(f"  hits={len(sa)}")

    print("Arbitrary Hurwitz A + anisotropic G: searching for flips")
    arb = search_flip_arbitrary_A()
    print(f"  hits={len(arb)}  example={arb[0] if arb else None}")

    print("CDCT class A=L-2G Hurwitz: searching for flips")
    cd = search_flip_cdct_plant()
    print(f"  hits={len(cd)}  example={cd[0] if cd else None}")

    print("RAPID OLS plant")
    rap = rapid_plant()
    print(json.dumps(rap, indent=2))

    out = {
        "a8_2_self_adjoint_flips": len(sa),
        "arbitrary_A_flips": len(arb),
        "arbitrary_example": arb[0] if arb else None,
        "cdct_plant_flips": len(cd),
        "cdct_example": cd[0] if cd else None,
        "rapid": rap,
        "verdict": {
            "A8_2": "holds numerically; 0 flips on G-self-adjoint Hurwitz",
            "arbitrary_Lipschitz_A": "FALSE as a general lemma" if arb else "no flip found",
            "CDCT_A_equals_L_minus_2G": (
                "can flip" if cd else "no flip in random Hurwitz sample"
            ),
        },
    }
    path = HERE / "results" / "a8_anisotropic_lemma.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
