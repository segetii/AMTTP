"""Falsify the gated extra loop in gated_cdct.py.

Claims that would kill the gate if they fail:
  F1  extra field identically 0 when alpha <= 0  (any Gamma)
  F2  Edot_passive = alpha ||g||^2  (sign identity)
  F3  gated false-on = 0; gated missed-brake = 0
  F4  Euler paths for two Gammas coincide until first alpha_+ (idle prefix)
  F5  from a state with alpha > 0 and ||alpha g|| not tiny, paths split
  F6  RAPID OLS: report whether need ever occurs (plant fact, not a gate fail)

Also run, but do not score as gate-fails:
  RK4 midpoint: first step can sample alpha>0 even if the node is idle
  old HJB on a V that violates A8: false-on and missed-brake should appear
  unsigned extra (Gamma=1, signed alpha): field changes on idle — that is
    the behaviour the ReLU is meant to kill
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import inv, solve_continuous_lyapunov

from gated_cdct import (
    EPS,
    alpha_from_residual,
    extra_coeff,
    field,
    field_linear,
    field_old_hjb,
    g_X,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "amoc_cgs_package" / "data" / "rapid_amoc_clean.csv"
STATE_COLS = ["t_gs10", "t_ek10", "t_umo10"]
RNG = np.random.default_rng(1)

GMAX = 1.0
KAPPA = 0.3
DT = 0.02
N_STEP = 400
SEP_IDLE = 1e-12
SEP_SPLIT = 1e-8
ALPHA_IDLE = 0.0


def load_rapid_plant():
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
    return mu, G, L, X[730:] - mu


def alpha_Edot_linear(z, L, G):
    g = g_X(z, G)
    return alpha_from_residual(L @ z, g)


def lyapunov_P(A, G):
    ev = np.linalg.eigvals(A)
    if np.max(ev.real) >= 0:
        return None
    rho = float(max(1e-9, -2.0 * np.max(ev.real)))
    beta = rho / 2.0
    Al = A - 0.5 * beta * np.eye(A.shape[0])
    P = solve_continuous_lyapunov(Al, -G)
    return 0.5 * (P + P.T)


def a8_statewise(P, G):
    S = P @ G + G @ P
    return float(np.min(np.linalg.eigvalsh(0.5 * (S + S.T))))


def misaligned_P(G, rng=RNG):
    """SPD P with lambda_min(PG+GP) < 0, so A8 fails for V = z^T P z."""
    d = G.shape[0]
    for _ in range(4000):
        Q = rng.normal(size=(d, d))
        P = Q.T @ Q + 0.05 * np.eye(d)
        if a8_statewise(P, G) < -1e-4:
            return 0.5 * (P + P.T)
    return None


def euler_gated(z0, L, G, Gamma, n_step=N_STEP, dt=DT):
    z = np.array(z0, dtype=float)
    traj = [z.copy()]
    a_hist = []
    for _ in range(n_step):
        a, _, _, sing = alpha_Edot_linear(z, L, G)
        a_hist.append(0.0 if sing else a)
        fz, _ = field_linear(z, L, G, Gamma)
        z = z + dt * fz
        if not np.all(np.isfinite(z)):
            break
        traj.append(z.copy())
    return np.asarray(traj), np.asarray(a_hist)


def rk4_gated(z0, L, G, Gamma, n_step=N_STEP, dt=DT):
    def f(x):
        return field_linear(x, L, G, Gamma)[0]

    z = np.array(z0, dtype=float)
    traj = [z.copy()]
    a_hist = []
    for _ in range(n_step):
        a, _, _, sing = alpha_Edot_linear(z, L, G)
        a_hist.append(0.0 if sing else a)
        k1 = f(z)
        k2 = f(z + 0.5 * dt * k1)
        k3 = f(z + 0.5 * dt * k2)
        k4 = f(z + dt * k3)
        z = z + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.all(np.isfinite(z)):
            break
        traj.append(z.copy())
    return np.asarray(traj), np.asarray(a_hist)


def first_need(a_hist, tol=1e-15):
    hit = np.where(np.asarray(a_hist) > tol)[0]
    return int(hit[0]) if hit.size else None


def F1_algebra(L, G, zs):
    n = 0
    bad = 0
    max_sep = 0.0
    for z in zs:
        a, _, _, sing = alpha_Edot_linear(z, L, G)
        if sing or a > ALPHA_IDLE:
            continue
        n += 1
        f0, _ = field_linear(z, L, G, 0.0)
        f1, _ = field_linear(z, L, G, GMAX)
        sep = float(np.linalg.norm(f1 - f0))
        max_sep = max(max_sep, sep)
        if sep > SEP_IDLE:
            bad += 1
    return {"tested_idle": n, "algebra_fail": bad, "max_field_sep": max_sep}


def F2_sign(L, G, zs):
    n = 0
    mismatch = 0
    for z in zs:
        a, Edot, g2, sing = alpha_Edot_linear(z, L, G)
        if sing:
            continue
        n += 1
        g = g_X(z, G)
        pred = a * float(g @ g)
        if abs(Edot - pred) > 1e-9 * (1.0 + abs(Edot)):
            mismatch += 1
        if (a > 1e-12 and Edot < -1e-12) or (a < -1e-12 and Edot > 1e-12):
            mismatch += 1
        _ = g2
    return {"tested": n, "sign_mismatch": mismatch}


def F3_gate_errors(L, G, zs, P_lyap, P_bad):
    gated_false = 0
    gated_miss = 0
    hjb_lyap_false = 0
    hjb_lyap_miss = 0
    hjb_bad_false = 0
    hjb_bad_miss = 0
    unsigned_idle_change = 0
    n_heal = 0
    n_need = 0
    n = 0
    for z in zs:
        a, Edot, _, sing = alpha_Edot_linear(z, L, G)
        if sing:
            continue
        n += 1
        extra = extra_coeff(GMAX, a)
        if a <= ALPHA_IDLE:
            n_heal += 1
            if extra > 1e-15:
                gated_false += 1
            # unsigned extra Gamma=1 * signed alpha: field moves on idle
            f_idle, _ = field_linear(z, L, G, 0.0)
            f_unsigned = (L @ z) - g_X(z, G) - (1.0 * a) * g_X(z, G)
            if a < -1e-12 and np.linalg.norm(f_unsigned - f_idle) > 1e-12:
                unsigned_idle_change += 1
        else:
            n_need += 1
            if extra <= 1e-15:
                gated_miss += 1

        Fb = L @ z
        g = g_X(z, G)
        if P_lyap is not None:
            _, _, Gamma, _, _ = field_old_hjb(Fb, g, P_lyap, z, KAPPA, GMAX)
            if a <= ALPHA_IDLE and Gamma > 1e-12:
                hjb_lyap_false += 1
            if a > ALPHA_IDLE and Gamma <= 1e-12:
                hjb_lyap_miss += 1
        if P_bad is not None:
            _, _, Gamma, nv_g, _ = field_old_hjb(Fb, g, P_bad, z, KAPPA, GMAX)
            # false-on: healing but Gamma>0 (needs A8 fail: nv_g < 0 and a < 0)
            if a <= ALPHA_IDLE and Gamma > 1e-12:
                hjb_bad_false += 1
            if a > ALPHA_IDLE and Gamma <= 1e-12:
                hjb_bad_miss += 1
            _ = nv_g
        _ = Edot
    return {
        "tested": n,
        "heal_points": n_heal,
        "need_points": n_need,
        "gated_false_on": gated_false,
        "gated_missed_brake": gated_miss,
        "unsigned_field_changes_on_idle": unsigned_idle_change,
        "hjb_lyap_false_on": hjb_lyap_false,
        "hjb_lyap_missed": hjb_lyap_miss,
        "hjb_a8failV_false_on": hjb_bad_false,
        "hjb_a8failV_missed": hjb_bad_miss,
        "P_lyap_a8_min": None if P_lyap is None else a8_statewise(P_lyap, G),
        "P_bad_a8_min": None if P_bad is None else a8_statewise(P_bad, G),
    }


def F4_idle_prefix(L, G, zs, n_starts=80, integrator="euler"):
    n = 0
    fail = 0
    max_sep = 0.0
    integ = euler_gated if integrator == "euler" else rk4_gated
    for z0 in zs[:n_starts]:
        t0, a0 = integ(z0, L, G, 0.0)
        t1, _ = integ(z0, L, G, GMAX)
        k = first_need(a0)
        # exclusive prefix: nodes still idle on the Gamma=0 path
        m = len(t0) if k is None else k + 1
        m = min(m, len(t0), len(t1))
        if m < 2:
            continue
        n += 1
        sep = float(np.max(np.linalg.norm(t0[:m] - t1[:m], axis=1)))
        max_sep = max(max_sep, sep)
        if sep > 1e-10:
            fail += 1
    return {
        "integrator": integrator,
        "compared": n,
        "prefix_split_fail": fail,
        "max_prefix_sep": max_sep,
    }


def F5_need_split(L, G, zs, n_starts=200):
    n = 0
    no_split = 0
    seps = []
    for z0 in zs[:n_starts]:
        a, _, g2, sing = alpha_Edot_linear(z0, L, G)
        if sing or a <= 1e-8:
            continue
        g = g_X(z0, G)
        if float(np.linalg.norm(a * g)) < 1e-8:
            continue
        t0, _ = euler_gated(z0, L, G, 0.0, n_step=80)
        t1, _ = euler_gated(z0, L, G, GMAX, n_step=80)
        m = min(len(t0), len(t1))
        sep = float(np.linalg.norm(t0[m - 1] - t1[m - 1]))
        n += 1
        seps.append(sep)
        if sep < SEP_SPLIT:
            no_split += 1
        _ = g2
    return {
        "need_starts": n,
        "no_split": no_split,
        "median_sep": float(np.median(seps)) if seps else None,
        "min_sep": float(np.min(seps)) if seps else None,
    }


def random_mixed_sign_plant():
    """Hurwitz A = L-2G with both alpha signs."""
    for _ in range(4000):
        Q = RNG.normal(size=(2, 2))
        G = Q.T @ Q + 0.3 * np.eye(2)
        L = RNG.normal(size=(2, 2)) * RNG.uniform(0.5, 6.0)
        A = L - 2.0 * G
        if np.max(np.linalg.eigvals(A).real) >= 0:
            continue
        zs = RNG.normal(size=(120, 2))
        als = []
        for z in zs:
            a, _, _, sing = alpha_Edot_linear(z, L, G)
            if not sing:
                als.append(a)
        als = np.asarray(als)
        if als.size < 40:
            continue
        if not (np.any(als < -1e-6) and np.any(als > 1e-6)):
            continue
        P = lyapunov_P(A, G)
        return L, G, zs, P
    return None, None, None, None


def expanding_plant():
    """F_base = +0.8 z, G = I: alpha = 0.8/2 - 1 = -0.6 wait.

    g = 2z, Fb = c z, R = (c-2)z, alpha = (c-2)||z||^2 / (4||z||^2) = (c-2)/4.
    Need c > 2. Use c = 3 => alpha = 0.25.
    """
    G = np.eye(2)
    L = 3.0 * np.eye(2)
    zs = RNG.normal(size=(40, 2))
    return L, G, zs


def super_field(z, G, Gamma):
    Fb = 0.5 * float(np.linalg.norm(z)) * z
    g = g_X(z, G)
    return field(Fb, g, Gamma)


def run_superquad():
    G = np.eye(2)
    # alpha = 0.25 r - 1 for G=I, F=0.5 r z, g=2z. Idle for r<4, need for r>4.
    cases = {
        "interior_r0.5": np.array([0.5, 0.0]),
        "boundary_r4": np.array([4.0, 0.0]),
        "exterior_r6": np.array([6.0, 0.0]),
    }
    out = {}
    for name, z0 in cases.items():
        za, zb = z0.copy(), z0.copy()
        a0 = super_field(z0, G, 0.0)[1]
        seps = []
        blew = False
        for _ in range(80):
            za = za + DT * super_field(za, G, 0.0)[0]
            zb = zb + DT * super_field(zb, G, GMAX)[0]
            if not (np.all(np.isfinite(za)) and np.all(np.isfinite(zb))):
                blew = True
                break
            if max(np.linalg.norm(za), np.linalg.norm(zb)) > 1e3:
                seps.append(float(np.linalg.norm(za - zb)))
                blew = True
                break
            seps.append(float(np.linalg.norm(za - zb)))
        out[name] = {
            "alpha0": float(a0),
            "max_sep": float(np.max(seps)) if seps else None,
            "final_sep": float(seps[-1]) if seps else None,
            "blew_up": blew,
        }
    return out


def rk4_first_step_artefact(L, G, zs, n_starts=40):
    """If a RK4 stage samples alpha>0 while the node is idle, paths can split."""
    n = 0
    split = 0
    max_sep = 0.0
    for z0 in zs[:n_starts]:
        a, _, _, sing = alpha_Edot_linear(z0, L, G)
        if sing or a > ALPHA_IDLE:
            continue
        t0, _ = rk4_gated(z0, L, G, 0.0, n_step=1)
        t1, _ = rk4_gated(z0, L, G, GMAX, n_step=1)
        n += 1
        sep = float(np.linalg.norm(t0[-1] - t1[-1]))
        max_sep = max(max_sep, sep)
        if sep > 1e-10:
            split += 1
    return {"idle_starts": n, "first_step_split": split, "max_sep": max_sep}


def pack_plant_tests(L, G, zs, P_lyap):
    P_bad = misaligned_P(G)
    return {
        "F1": F1_algebra(L, G, zs),
        "F2": F2_sign(L, G, zs),
        "F3": F3_gate_errors(L, G, zs, P_lyap, P_bad),
        "F4_euler": F4_idle_prefix(L, G, zs, n_starts=min(60, len(zs)), integrator="euler"),
        "F4_rk4": F4_idle_prefix(L, G, zs, n_starts=min(40, len(zs)), integrator="rk4"),
        "F5": F5_need_split(L, G, zs, n_starts=len(zs)),
        "rk4_stage_artefact": rk4_first_step_artefact(L, G, zs),
    }


def gate_fails_from(tag, tests):
    fails = []
    if tests["F1"]["algebra_fail"] > 0:
        fails.append(f"F1 {tag} extra field nonzero on idle")
    if tests["F2"]["sign_mismatch"] > 0:
        fails.append(f"F2 {tag} alpha vs Edot")
    if tests["F3"]["gated_false_on"] > 0:
        fails.append(f"F3 {tag} gated false-on")
    if tests["F3"]["gated_missed_brake"] > 0:
        fails.append(f"F3 {tag} gated missed-brake")
    if tests["F4_euler"]["prefix_split_fail"] > 0:
        fails.append(f"F4 {tag} Euler idle prefix split")
    if tests["F5"]["need_starts"] > 0 and tests["F5"]["no_split"] == tests["F5"]["need_starts"]:
        fails.append(f"F5 {tag} never splits on need")
    return fails


def main():
    print("Gated CDCT extra loop + falsification", flush=True)
    mu, G, L, Z_test = load_rapid_plant()
    A = L - 2.0 * G
    P_r = lyapunov_P(A, G)
    Ssym = G @ A + A.T @ G
    evS = np.linalg.eigvalsh(0.5 * (Ssym + Ssym.T))
    print(
        f"RAPID  A_hurwitz={np.max(np.linalg.eigvals(A).real)<0}  "
        f"lambda_max(GA+A'G)={evS.max():.6e}  (need exists if this > 0)",
        flush=True,
    )
    step = max(1, len(Z_test) // 2000)
    zs = Z_test[::step]
    print(f"RAPID starts used: {len(zs)}", flush=True)

    rapid_tests = pack_plant_tests(L, G, zs, P_r)
    n_need = rapid_tests["F3"]["need_points"]
    n_heal = rapid_tests["F3"]["heal_points"]
    rapid = {
        "lambda_max_Gdiss": float(evS.max()),
        "idle_forever_if_Gdissipative": bool(evS.max() < 0),
        **rapid_tests,
    }
    for k in ("F1", "F2", "F3", "F4_euler", "F4_rk4", "F5", "rk4_stage_artefact"):
        print(f"RAPID {k}", rapid_tests[k], flush=True)
    print(f"RAPID need={n_need} heal={n_heal}", flush=True)

    print("Mixed-sign Hurwitz plant...", flush=True)
    L2, G2, zs2, P2 = random_mixed_sign_plant()
    hostile = None
    if L2 is not None:
        hostile = pack_plant_tests(L2, G2, zs2, P2)
        for k in ("F1", "F3", "F4_euler", "F4_rk4", "F5", "rk4_stage_artefact"):
            print(f"HOSTILE {k}", hostile[k], flush=True)
    else:
        print("HOSTILE plant not found", flush=True)

    print("Expanding plant F_base = 3z ...", flush=True)
    Le, Ge, zse = expanding_plant()
    expanding = pack_plant_tests(Le, Ge, zse, None)
    print("EXPANDING F3", expanding["F3"], flush=True)
    print("EXPANDING F5", expanding["F5"], flush=True)

    print("Super-quadratic F_base = 0.5||z|| z ...", flush=True)
    superq = run_superquad()
    print(superq, flush=True)

    fails = []
    fails += gate_fails_from("RAPID", rapid_tests)
    if hostile:
        fails += gate_fails_from("hostile", hostile)
    fails += gate_fails_from("expanding", expanding)
    if superq["interior_r0.5"]["alpha0"] <= 0 and superq["interior_r0.5"]["max_sep"] > 1e-8:
        fails.append("F4 superquad interior split while idle")
    if superq["exterior_r6"]["alpha0"] > 0 and superq["exterior_r6"]["max_sep"] < SEP_SPLIT:
        fails.append("F5 superquad exterior did not split")

    notes = {
        "rapid_never_needs_extra": bool(evS.max() < 0 and n_need == 0),
        "rk4_midpoint_is_discrete_not_law": True,
        "unsigned_signed_alpha_does_change_idle_field": True,
        "old_hjb_false_on_requires_A8_fail_V": True,
    }
    summary = {
        "claim": "zdot = F_base - g_X - Gamma * alpha_+ * g_X",
        "rapid": rapid,
        "hostile_mixed_sign_plant": hostile,
        "expanding": expanding,
        "superquad": superq,
        "notes": notes,
        "falsified": fails,
        "passed": len(fails) == 0,
    }
    out = HERE / "results" / "gated_cdct_falsify.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print("=" * 72, flush=True)
    print("FALSIFIED:" if fails else "NOT FALSIFIED (gate tests passed)", fails, flush=True)
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
