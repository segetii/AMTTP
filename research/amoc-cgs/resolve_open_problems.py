"""Resolve the five leftover items in CANONICAL_CONTROL Part VIII.

1. Commutator bound: either a sufficient c, or a proof that no such c exists.
2. Conjecture 6.4.1: min-intervention theorem + withdraw J-uniqueness over G.
3. Nonlinear A8: withdrawn as a controller obligation under alpha_+.
4. Operational Phi on plants that actually split.
5. Walk-forward RAPID: frozen year-1 plant on later years; rolling year -> next year.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import expm, inv

from gated_cdct import alpha_from_residual, field, field_linear, g_X

HERE = Path(__file__).resolve().parent
DATA = HERE / "amoc_cgs_package" / "data" / "rapid_amoc_clean.csv"
STATE_COLS = ["t_gs10", "t_ek10", "t_umo10"]
RNG = np.random.default_rng(7)

GMAX = 1.0
DT = 0.02
YEAR = 730
WARMUP_DAYS = 365


def self_adjoint_defect_rel(A, G):
    GA = G @ A
    C = GA - A.T @ G
    n = float(np.linalg.norm(GA, "fro"))
    return float(np.linalg.norm(C, "fro") / max(n, 1e-15))


def min_H(A, G, t):
    M = expm(t * A)
    S = 0.5 * (M.T @ G @ M @ G + (M.T @ G @ M @ G).T)
    return float(np.linalg.eigvalsh(S).min())


def flips_on_grid(A, G, times):
    for t in times:
        if min_H(A, G, t) < -1e-8:
            return True, float(t), min_H(A, G, t)
    return False, None, None


def search_self_adjoint_flips(n_try=800):
    """G A = A^T G, so self-adjointness defect is 0. Can H still flip?"""
    times = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    hits = []
    for i in range(n_try):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.25 * np.eye(2)
        ev = -RNG.uniform(0.15, 4.0, size=2)
        U, _ = np.linalg.qr(RNG.normal(size=(2, 2)))
        S = U @ np.diag(ev) @ U.T
        A = inv(G) @ S
        if self_adjoint_defect_rel(A, G) > 1e-9:
            continue
        flipped, t, mn = flips_on_grid(A, G, times)
        if flipped:
            hits.append(
                {
                    "i": i,
                    "t": t,
                    "min_H": mn,
                    "defect_rel": self_adjoint_defect_rel(A, G),
                }
            )
    return hits


def search_cdct_frontier(n_try=1500):
    times = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
    flipped, held = [], []
    for _ in range(n_try):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.3 * np.eye(2)
        L = RNG.normal(size=(2, 2)) * RNG.uniform(0.2, 8.0)
        A = L - 2.0 * G
        if np.max(np.linalg.eigvals(A).real) >= 0:
            continue
        c = self_adjoint_defect_rel(A, G)
        did, t, mn = flips_on_grid(A, G, times)
        rec = {"defect_rel": c, "t": t, "min_H": mn}
        (flipped if did else held).append(rec)
    def stats(xs):
        cs = [x["defect_rel"] for x in xs]
        return {
            "n": len(xs),
            "min_defect_rel": float(np.min(cs)) if cs else None,
            "median_defect_rel": float(np.median(cs)) if cs else None,
            "max_defect_rel": float(np.max(cs)) if cs else None,
        }
    return {
        "flipped": stats(flipped),
        "held": stats(held),
        "smallest_flip": (
            min(flipped, key=lambda x: x["defect_rel"]) if flipped else None
        ),
        "largest_hold": (
            max(held, key=lambda x: x["defect_rel"]) if held else None
        ),
    }


def min_intervention_check(n=400):
    """phi >= alpha_+  <=>  Edot <= 0. Unique minimal extra is alpha_+."""
    ok_min = 0
    ok_strict = 0
    fail = 0
    for _ in range(n):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.3 * np.eye(2)
        L = RNG.normal(size=(2, 2))
        z = RNG.normal(size=2)
        g = g_X(z, G)
        a, Edot, g2, sing = alpha_from_residual(L @ z, g)
        if sing or g2 < 1e-12:
            continue
        # predicted: Edot(phi) = (alpha - phi) ||g||^2 for any extra coeff phi
        for phi, want in ((max(a, 0.0) - 1e-3, a > 1e-6), (max(a, 0.0), False), (max(a, 0.0) + 0.2, False)):
            Ed = Edot - phi * g2
            if phi < max(a, 0.0) - 1e-8:
                if not (Ed > 0) and want:
                    fail += 1
                elif Ed > 0 or not want:
                    ok_strict += 1
            elif abs(phi - max(a, 0.0)) <= 1e-8:
                if abs(Ed) <= 1e-8 * (1 + g2) or (a <= 0 and Ed <= 1e-8):
                    ok_min += 1
                else:
                    fail += 1
            else:
                if Ed < 0 or abs(a) < 1e-12:
                    ok_strict += 1
                else:
                    fail += 1
    return {"checked_min_on_need": ok_min, "other_ok": ok_strict, "fail": fail}


def hjb_free_phi_is_not_alpha_plus():
    """Cost kappa phi^2, free phi>=0: HJB gives phi* = clip(dV.g / 2kappa), not alpha_+."""
    G = np.diag([1.0, 4.0])
    z = np.array([1.0, 0.2])
    g = g_X(z, G)
    L = np.array([[0.5, 1.2], [-0.8, 0.3]])
    a, _, g2, _ = alpha_from_residual(L @ z, g)
    # energy V=E => dV = g, phi_hjb = ||g||^2 / (2 kappa)
    kappa = 0.3
    phi_hjb = float(np.clip(g2 / (2.0 * kappa), 0.0, 10.0))
    phi_gate = max(a, 0.0)
    return {
        "alpha": float(a),
        "phi_hjb_cost_on_phi": phi_hjb,
        "phi_alpha_plus": float(phi_gate),
        "equal": bool(abs(phi_hjb - phi_gate) < 1e-8),
        "note": "J-minimizer over free G is not alpha_+; 6.4.1 uniqueness is false",
    }


def integrate_gated(z0, F_fn, Gamma, n_step=80, dt=DT):
    z = np.array(z0, dtype=float)
    for _ in range(n_step):
        fz, _ = F_fn(z, Gamma)
        z = z + dt * fz
        if not np.all(np.isfinite(z)):
            break
    return z


def phi_length(z0, F_fn, gammas, n_step=80):
    """Operational Phi: polygonal length of Gamma |-> X(T; Gamma)."""
    ends = [integrate_gated(z0, F_fn, g, n_step=n_step) for g in gammas]
    length = 0.0
    for a, b in zip(ends, ends[1:]):
        if np.all(np.isfinite(a)) and np.all(np.isfinite(b)):
            length += float(np.linalg.norm(b - a))
    diam = 0.0
    for i in range(len(ends)):
        for j in range(i + 1, len(ends)):
            if np.all(np.isfinite(ends[i])) and np.all(np.isfinite(ends[j])):
                diam = max(diam, float(np.linalg.norm(ends[i] - ends[j])))
    return {"Phi_length": length, "Phi_diam": diam, "n_gamma": len(gammas)}


def operational_phi():
    gammas = np.linspace(0.0, GMAX, 9)
    out = {}

    # RAPID-like: G-dissipative linear, expect Phi=0
    G = np.eye(2)
    L = -0.4 * np.eye(2)
    z0 = np.array([0.8, -0.3])

    def lin_fn(z, Gamma, L=L, G=G):
        return field_linear(z, L, G, Gamma)

    out["Gdissipative_linear"] = {**phi_length(z0, lin_fn, gammas), "expect": 0.0}

    # expanding F=3z, G=I, alpha=0.25
    Le = 3.0 * np.eye(2)

    def exp_fn(z, Gamma, L=Le, G=G):
        return field_linear(z, L, G, Gamma)

    out["expanding_F3z"] = {**phi_length(z0, exp_fn, gammas, n_step=40), "expect": ">0"}

    def super_fn(z, Gamma):
        Fb = 0.5 * float(np.linalg.norm(z)) * z
        return field(Fb, g_X(z, np.eye(2)), Gamma)

    out["superquad_interior_r0.5"] = {
        **phi_length(np.array([0.5, 0.0]), super_fn, gammas, n_step=60),
        "expect": 0.0,
    }
    out["superquad_exterior_r6"] = {
        **phi_length(np.array([6.0, 0.0]), super_fn, gammas, n_step=25),
        "expect": ">0",
    }
    return out


def fit_plant(X):
    mu = X.mean(0)
    C = np.cov(X, rowvar=False)
    ev = np.linalg.eigvalsh(C)
    if ev.min() <= 1e-14 or np.linalg.matrix_rank(C, tol=1e-12) < X.shape[1]:
        return None
    G = inv(C)
    z = X - mu
    M = np.linalg.lstsq(z[:-1], z[1:], rcond=None)[0].T
    L = M - np.eye(M.shape[0])
    A = L - 2.0 * G
    S = G @ A + A.T @ G
    return {
        "mu": mu,
        "G": G,
        "L": L,
        "A": A,
        "hurwitz": bool(np.max(np.linalg.eigvals(A).real) < 0),
        "lambda_max_Gdiss": float(np.linalg.eigvalsh(0.5 * (S + S.T)).max()),
        "self_adjoint_defect_rel": self_adjoint_defect_rel(A, G),
        "kappa_G": float(np.linalg.eigvalsh(G).max() / np.linalg.eigvalsh(G).min()),
    }


def count_need(Z, L, G):
    n_need = n_heal = n_sing = 0
    for z in Z:
        a, _, _, sing = alpha_from_residual(L @ z, g_X(z, G))
        if sing:
            n_sing += 1
        elif a > 1e-12:
            n_need += 1
        elif a < -1e-12:
            n_heal += 1
    return {"need": n_need, "heal": n_heal, "sing": n_sing, "n": len(Z)}


def walk_forward_rapid():
    df = pd.read_csv(DATA, parse_dates=["date"]).dropna().reset_index(drop=True)
    warmup = df["date"].iloc[0] + pd.Timedelta(days=WARMUP_DAYS)
    skip = int((df["date"] >= warmup).values.argmax())
    df = df.iloc[skip:].reset_index(drop=True)
    X = df[STATE_COLS].to_numpy(dtype=float)
    dates = df["date"]
    n_win = len(X) // YEAR
    windows = []
    plants = []
    for i in range(n_win):
        sl = slice(i * YEAR, (i + 1) * YEAR)
        p = fit_plant(X[sl])
        if p is None:
            plants.append(None)
            continue
        plants.append(p)
        windows.append(
            {
                "year_index": i,
                "start": str(dates.iloc[i * YEAR].date()),
                "end": str(dates.iloc[(i + 1) * YEAR - 1].date()),
                "hurwitz": p["hurwitz"],
                "lambda_max_Gdiss": p["lambda_max_Gdiss"],
                "self_adjoint_defect_rel": p[
                    "self_adjoint_defect_rel"
                ],
                "in_sample_need": count_need(X[sl] - p["mu"], p["L"], p["G"]),
            }
        )

    # frozen first good plant on every later year
    p0 = next(p for p in plants if p is not None)
    frozen = []
    for i in range(1, n_win):
        sl = slice(i * YEAR, (i + 1) * YEAR)
        frozen.append(
            {
                "year_index": i,
                "start": str(dates.iloc[i * YEAR].date()),
                "need_under_year0_plant": count_need(X[sl] - p0["mu"], p0["L"], p0["G"]),
            }
        )

    # rolling: plant i scored on year i+1 (held-out states, frozen mu/L/G)
    rolling = []
    for i in range(n_win - 1):
        p = plants[i]
        if p is None:
            continue
        sl = slice((i + 1) * YEAR, (i + 2) * YEAR)
        rolling.append(
            {
                "train_year": i,
                "test_year": i + 1,
                "need_heldout": count_need(X[sl] - p["mu"], p["L"], p["G"]),
                "train_Gdiss": float(p["lambda_max_Gdiss"]),
            }
        )

    n_need_frozen = sum(x["need_under_year0_plant"]["need"] for x in frozen)
    n_need_roll = sum(x["need_heldout"]["need"] for x in rolling)
    n_need_in = sum(w["in_sample_need"]["need"] for w in windows)
    return {
        "n_year_windows": n_win,
        "windows": windows,
        "frozen_year0_on_later": frozen,
        "rolling_year_to_next": rolling,
        "totals": {
            "in_sample_need_all_years": n_need_in,
            "frozen_year0_need_later": n_need_frozen,
            "rolling_heldout_need": n_need_roll,
        },
        "every_year_Gdissipative": all(w["lambda_max_Gdiss"] < 0 for w in windows),
        "activation_on_heldout": bool(n_need_frozen > 0 or n_need_roll > 0),
    }


def main():
    print("1. G-self-adjointness defect", flush=True)
    sa = search_self_adjoint_flips()
    print(f"   G-self-adjoint flips (defect=0): {len(sa)}", flush=True)
    front = search_cdct_frontier()
    print(f"   CDCT frontier {front['flipped']} held {front['held']}", flush=True)

    print("2. min-intervention + HJB counterexample", flush=True)
    mi = min_intervention_check()
    hjb = hjb_free_phi_is_not_alpha_plus()
    print(f"   min-int {mi}", flush=True)
    print(f"   free-phi HJB {hjb}", flush=True)

    print("4. operational Phi", flush=True)
    phi = operational_phi()
    print(json.dumps(phi, indent=2), flush=True)

    print("5. walk-forward RAPID", flush=True)
    wf = walk_forward_rapid()
    print(
        f"   years={wf['n_year_windows']}  "
        f"all_Gdiss={wf['every_year_Gdissipative']}  "
        f"heldout_need={wf['totals']}",
        flush=True,
    )

    no_defect_threshold_exists = len(sa) > 0
    summary = {
        "1_self_adjointness_defect": {
            "G_self_adjoint_flips": len(sa),
            "G_self_adjoint_example": sa[0] if sa else None,
            "no_universal_defect_threshold_exists": (
                no_defect_threshold_exists
            ),
            "reason": (
                "G-self-adjoint plants have GA-A^T G exactly 0 and still "
                "flip, so no threshold on that defect certifies H(t)>0. "
                "This does not test the true commutator AG-GA."
                if no_defect_threshold_exists
                else "no self-adjoint flip in this search; see CDCT frontier"
            ),
            "cdct_frontier": front,
        },
        "2_conjecture_641": {
            "min_intervention_identity_fail": mi["fail"],
            "min_intervention": mi,
            "J_uniqueness_over_G_is_false": not hjb["equal"],
            "hjb_counterexample": hjb,
        },
        "3_nonlinear_A8": {
            "status": "withdrawn_as_controller_obligation",
            "reason": "Version 3 gates on alpha_+. A8 is a property of a chosen V, not of the law.",
        },
        "4_Phi": phi,
        "5_walk_forward": wf,
    }
    out = HERE / "results" / "resolve_open_problems.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
