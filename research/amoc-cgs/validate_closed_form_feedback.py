"""Validate two closed-form feedback laws before adding them to the paper.

Law A (target rate):
    q = [alpha_hat + eta + d_parallel]_+
    Guarantees Edot <= -eta ||g||^2 if
    alpha_true <= alpha_hat + d_parallel.

Law B (threat scaled):
    q = (1+k) [alpha_hat + d_parallel]_+
    Guarantees Edot <= 0 under the same error bound, and
    Edot <= -k [alpha_hat+d_parallel]_+ ||g||^2 on robust need states.

The script checks the identities by Monte Carlo, on synthetic nonlinear
plants, and on chronologically held-out RAPID AMOC transitions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh, inv

from gated_cdct import (
    alpha_from_residual,
    g_X,
    target_rate_coeff,
    threat_scaled_coeff,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "amoc_cgs_package" / "data" / "rapid_amoc_clean.csv"
OUT = HERE / "results" / "closed_form_feedback_validation.json"
STATE_COLS = ["t_gs10", "t_ek10", "t_umo10"]
RNG = np.random.default_rng(29)
TOL = 1e-11


def monte_carlo(n=100_000):
    target_fail = 0
    scaled_fail = 0
    scaled_bound_fail = 0
    exact_idle_fail = 0
    target_acts_while_healing = 0

    for _ in range(n):
        alpha_hat = float(RNG.normal())
        d = float(RNG.uniform(0.0, 1.0))
        error = float(RNG.uniform(-d, d))
        alpha_true = alpha_hat + error
        eta = float(RNG.uniform(1e-4, 0.5))
        k = float(RNG.uniform(1e-4, 2.0))

        qt = target_rate_coeff(alpha_hat, eta, d)
        if alpha_true - qt > -eta + TOL:
            target_fail += 1
        if alpha_true < 0.0 and qt > 0.0:
            target_acts_while_healing += 1

        y = alpha_hat + d
        qs = threat_scaled_coeff(alpha_hat, k, d)
        if alpha_true - qs > TOL:
            scaled_fail += 1
        if y > 0.0 and alpha_true - qs > -k * y + TOL:
            scaled_bound_fail += 1

        q0 = threat_scaled_coeff(alpha_hat, k, 0.0)
        if alpha_hat <= 0.0 and q0 != 0.0:
            exact_idle_fail += 1

    return {
        "n": n,
        "target_rate_fail": target_fail,
        "threat_scaled_nonincrease_fail": scaled_fail,
        "threat_scaled_strict_bound_fail": scaled_bound_fail,
        "threat_scaled_exact_idle_fail": exact_idle_fail,
        "target_acts_while_true_healing": target_acts_while_healing,
        "note": (
            "Target-rate activation during healing is expected when descent is "
            "slower than the requested eta or uncertainty covers a possible climb."
        ),
    }


def evaluate_exact_plant(name, F_fn, starts, G, eta=0.05, k=0.25):
    target_fail = 0
    scaled_fail = 0
    target_active = 0
    scaled_active = 0
    rows = []
    for z in starts:
        g = g_X(z, G)
        a, _, g2, sing = alpha_from_residual(F_fn(z), g)
        if sing:
            continue
        qt = target_rate_coeff(a, eta, 0.0)
        qs = threat_scaled_coeff(a, k, 0.0)
        ct = a - qt
        cs = a - qs
        target_fail += int(ct > -eta + TOL)
        scaled_fail += int(cs > TOL)
        target_active += int(qt > 0.0)
        scaled_active += int(qs > 0.0)
        rows.append((a, qt, qs, ct, cs, g2))
    arr = np.asarray(rows)
    return {
        "name": name,
        "tested": len(rows),
        "alpha_min": float(arr[:, 0].min()),
        "alpha_max": float(arr[:, 0].max()),
        "target_rate_fail": target_fail,
        "target_active": target_active,
        "target_max_q": float(arr[:, 1].max()),
        "threat_scaled_fail": scaled_fail,
        "threat_scaled_active": scaled_active,
        "threat_scaled_max_q": float(arr[:, 2].max()),
    }


def synthetic():
    starts = RNG.normal(size=(500, 2))
    G = np.eye(2)
    expanding = evaluate_exact_plant(
        "linear expanding F=3z",
        lambda z: 3.0 * z,
        starts,
        G,
    )
    stable = evaluate_exact_plant(
        "linear stable F=-0.4z",
        lambda z: -0.4 * z,
        starts,
        G,
    )
    superquad = evaluate_exact_plant(
        "nonlinear superquad F=0.5||z||z",
        lambda z: 0.5 * float(np.linalg.norm(z)) * z,
        np.vstack(
            [
                0.5 * starts / np.linalg.norm(starts, axis=1, keepdims=True),
                6.0 * starts / np.linalg.norm(starts, axis=1, keepdims=True),
            ]
        ),
        G,
    )
    return {"expanding": expanding, "stable": stable, "superquad": superquad}


def load_rapid():
    df = pd.read_csv(DATA, parse_dates=["date"]).dropna().reset_index(drop=True)
    warmup = df["date"].iloc[0] + pd.Timedelta(days=365)
    skip = int((df["date"] >= warmup).values.argmax())
    return df.iloc[skip:].reset_index(drop=True)


def fit_rapid(cal):
    X = cal[STATE_COLS].to_numpy(dtype=float)
    mu = X.mean(0)
    z = X - mu
    C = np.cov(z, rowvar=False)
    G = inv(C)
    M = np.linalg.lstsq(z[:-1], z[1:], rcond=None)[0].T
    L = M - np.eye(3)
    A = L - 2.0 * G

    # alpha(z) is a generalized Rayleigh quotient:
    # z'(A'G+GA)z / (4 z'G^2 z).
    S = A.T @ G + G @ A
    alpha_modes = eigvalsh(0.5 * (S + S.T), 4.0 * (G @ G))
    alpha_max = float(alpha_modes.max())
    eta = max(1e-6, -0.5 * alpha_max) if alpha_max < 0.0 else 0.05

    dz = z[1:] - z[:-1]
    err = dz - (z[:-1] @ L.T)
    projected = []
    for zi, ei in zip(z[:-1], err):
        g = g_X(zi, G)
        g2 = float(g @ g)
        if g2 > 1e-12:
            projected.append(float(ei @ g) / g2)
    projected = np.asarray(projected)
    margins = {
        "none": 0.0,
        "q95_one_sided": max(0.0, float(np.quantile(projected, 0.95))),
        "q99_one_sided": max(0.0, float(np.quantile(projected, 0.99))),
        "cal_max_one_sided": max(0.0, float(np.max(projected))),
    }
    return mu, G, L, eta, alpha_modes, projected, margins


def score_rapid(df, mu, G, L, eta, k, margins):
    X = df[STATE_COLS].to_numpy(dtype=float)
    z = X - mu
    dz = z[1:] - z[:-1]
    rows = []
    for zi, dzi in zip(z[:-1], dz):
        g = g_X(zi, G)
        g2 = float(g @ g)
        if g2 <= 1e-12:
            continue
        a_hat, _, _, _ = alpha_from_residual(L @ zi, g)
        a_true, _, _, _ = alpha_from_residual(dzi, g)
        e_parallel = a_true - a_hat
        rows.append((a_hat, a_true, e_parallel, g2))
    arr = np.asarray(rows)

    result = {}
    for label, d in margins.items():
        target_fail = 0
        scaled_fail = 0
        scaled_bound_fail = 0
        covered = 0
        qt_all = []
        qs_all = []
        for a_hat, a_true, err, _ in arr:
            qt = target_rate_coeff(a_hat, eta, d)
            qs = threat_scaled_coeff(a_hat, k, d)
            y = a_hat + d
            covered += int(err <= d + TOL)
            target_fail += int(a_true - qt > -eta + TOL)
            scaled_fail += int(a_true - qs > TOL)
            if y > 0.0:
                scaled_bound_fail += int(a_true - qs > -k * y + TOL)
            qt_all.append(qt)
            qs_all.append(qs)
        qt_arr = np.asarray(qt_all)
        qs_arr = np.asarray(qs_all)
        result[label] = {
            "d_parallel": float(d),
            "coverage": float(covered / len(arr)),
            "target_fail": target_fail,
            "target_active": int(np.sum(qt_arr > 0.0)),
            "target_mean_q": float(qt_arr.mean()),
            "target_max_q": float(qt_arr.max()),
            "target_authority_loss_qmax1": int(np.sum(qt_arr > 1.0)),
            "scaled_nonincrease_fail": scaled_fail,
            "scaled_strict_bound_fail": scaled_bound_fail,
            "scaled_active": int(np.sum(qs_arr > 0.0)),
            "scaled_mean_q": float(qs_arr.mean()),
            "scaled_max_q": float(qs_arr.max()),
            "scaled_authority_loss_qmax1": int(np.sum(qs_arr > 1.0)),
        }
    return {
        "n_transitions": int(len(arr)),
        "alpha_hat_min": float(arr[:, 0].min()),
        "alpha_hat_max": float(arr[:, 0].max()),
        "alpha_true_min": float(arr[:, 1].min()),
        "alpha_true_max": float(arr[:, 1].max()),
        "projected_error_min": float(arr[:, 2].min()),
        "projected_error_max": float(arr[:, 2].max()),
        "margins": result,
    }


def rapid_validation():
    df = load_rapid()
    cal = df.iloc[:730].copy()
    test = df.iloc[730:].copy()
    mu, G, L, eta, alpha_modes, projected, margins = fit_rapid(cal)
    k = 0.25
    heldout = score_rapid(test, mu, G, L, eta, k, margins)
    return {
        "calibration_steps": 730,
        "heldout_steps": int(len(test)),
        "eta_from_passive_modal_margin": float(eta),
        "k": k,
        "passive_alpha_modes": [float(x) for x in alpha_modes],
        "cal_projected_error": {
            "min": float(projected.min()),
            "max": float(projected.max()),
            "q95": float(np.quantile(projected, 0.95)),
            "q99": float(np.quantile(projected, 0.99)),
        },
        "heldout": heldout,
        "interpretation": (
            "Quantile margins are empirical coverage claims, not deterministic "
            "bounds. cal_max is also not a hard future bound if held-out errors exceed it."
        ),
    }


def main():
    print("Closed-form feedback validation", flush=True)
    mc = monte_carlo()
    print("Monte Carlo", mc, flush=True)
    synth = synthetic()
    print("Synthetic", json.dumps(synth, indent=2), flush=True)
    rapid = rapid_validation()
    print(
        "RAPID eta",
        rapid["eta_from_passive_modal_margin"],
        "heldout n",
        rapid["heldout"]["n_transitions"],
        flush=True,
    )
    for name, row in rapid["heldout"]["margins"].items():
        print(name, row, flush=True)

    verdict_fail = (
        mc["target_rate_fail"]
        + mc["threat_scaled_nonincrease_fail"]
        + mc["threat_scaled_strict_bound_fail"]
        + mc["threat_scaled_exact_idle_fail"]
        + sum(
            r["target_rate_fail"] + r["threat_scaled_fail"]
            for r in synth.values()
        )
    )
    out = {
        "laws": {
            "target_rate": "q=[alpha_hat+eta+d_parallel]_+",
            "threat_scaled": "q=(1+k)[alpha_hat+d_parallel]_+",
        },
        "monte_carlo": mc,
        "synthetic": synth,
        "rapid": rapid,
        "algebraic_and_exact_plant_verdict": (
            "pass" if verdict_fail == 0 else "fail"
        ),
        "important_limit": (
            "Held-out guarantees hold only on transitions where the chosen "
            "d_parallel actually upper-bounds projected model error."
        ),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("verdict", out["algebraic_and_exact_plant_verdict"], flush=True)
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
