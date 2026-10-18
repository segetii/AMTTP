"""Validate the gated HJB controller and its Lyapunov safety composition."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from gated_cdct import (
    hjb_gated_feedback,
    hjb_with_target_filter,
    safety_bounded_hjb_feedback,
    target_rate_coeff,
)
from validate_conformal_feedback import (
    K,
    OUT as _CONFORMAL_OUT,
    Q_MAX,
    YEAR,
    calibrate,
    fit_plant,
    fit_state_scale,
    load_data,
    select_joint_operating_point,
    state_scale,
    transition_rows,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "hjb_feedback_validation.json"
RNG = np.random.default_rng(31)
TOL = 1e-10


def hamiltonian_grid_check(n=20_000):
    fail = 0
    dormant_fail = 0
    for _ in range(n):
        r = max(float(RNG.normal()), 0.0)
        vg = float(np.exp(RNG.normal()))
        kappa = float(np.exp(RNG.normal()))
        gamma_max = float(RNG.uniform(0.1, 3.0))
        out = hjb_gated_feedback(r, 0.0, vg, kappa, gamma_max)
        grid = np.linspace(0.0, gamma_max, 2001)
        H = kappa * grid**2 - grid * r * vg
        H_star = kappa * out["gamma"] ** 2 - out["gamma"] * r * vg
        if H_star > float(H.min()) + 1e-6:
            fail += 1

        idle = hjb_gated_feedback(-abs(float(RNG.normal())), 0.0, vg, kappa)
        if idle["gamma"] != 0.0 or idle["q_required"] != 0.0:
            dormant_fail += 1
    return {
        "n": n,
        "hamiltonian_minimizer_fail": fail,
        "exact_dormancy_fail": dormant_fail,
    }


def bounded_hamiltonian_grid_check(n=20_000):
    fail = 0
    dormant_fail = 0
    guarantee_fail = 0
    for _ in range(n):
        alpha_hat = float(RNG.normal())
        d = float(RNG.uniform(0.0, 0.8))
        error = float(RNG.uniform(-d, d))
        alpha_true = alpha_hat + error
        eta = float(RNG.uniform(0.0, 0.4))
        vg = float(np.exp(RNG.normal()))
        kappa = float(np.exp(RNG.normal()))
        q_max = float(RNG.uniform(0.2, 3.0))
        out = safety_bounded_hjb_feedback(
            alpha_hat, eta, d, vg, kappa, q_max
        )
        q_safe = target_rate_coeff(alpha_hat, eta, d)

        if q_safe == 0.0:
            if out["q_applied"] != 0.0:
                dormant_fail += 1
        elif q_safe <= q_max:
            grid = np.linspace(q_safe, q_max, 2001)
            H = kappa * grid**2 - grid * vg
            q = out["q_applied"]
            Hq = kappa * q**2 - q * vg
            if Hq > float(H.min()) + 1e-6:
                fail += 1
            if alpha_true - q > -eta + TOL:
                guarantee_fail += 1
    return {
        "n": n,
        "constrained_hamiltonian_minimizer_fail": fail,
        "exact_dormancy_fail": dormant_fail,
        "target_guarantee_fail_when_feasible_and_bound_holds": guarantee_fail,
    }


def prepare_rapid():
    df = load_data()
    X = df[["t_gs10", "t_ek10", "t_umo10"]].to_numpy(dtype=float)
    mu, G, L, alpha_modes, eta_natural = fit_plant(X[:YEAR])
    train_rows = transition_rows(X, 0, YEAR - 1, mu, G, L)
    conformal_rows = transition_rows(X, YEAR, 2 * YEAR, mu, G, L)
    test_rows = transition_rows(X, 2 * YEAR, len(X) - 1, mu, G, L)
    scale_model = fit_state_scale(train_rows)
    coverage_grid = [0.90, 0.95, 0.96, 0.965, 0.97, 0.975, 0.99]
    calibration = calibrate(conformal_rows, scale_model, coverage_grid)
    selected = select_joint_operating_point(
        calibration,
        scale_model,
        float(alpha_modes.max()),
        eta_natural,
    )
    if selected is None:
        raise RuntimeError("no authority-feasible conformal operating point")
    qconf = calibration[selected["label"]]["score_quantile"]

    # Dataset-calibrated intervention price: median robust-need state maps
    # to unsaturated Gamma=0.5 under V=(2/rho)E.
    A = L - 2.0 * G
    rho = max(1e-9, -2.0 * float(np.max(np.linalg.eigvals(A).real)))
    signals = []
    for row in conformal_rows:
        scale, _ = state_scale(row["grad_norm"], scale_model)
        d = qconf * scale
        r = max(row["alpha_hat"] + d, 0.0)
        if r > 0.0:
            value_grad_dot_g = (2.0 / rho) * row["grad_norm"] ** 2
            signals.append(r * value_grad_dot_g / 2.0)
    if not signals:
        raise RuntimeError("no robust-need calibration states for HJB kappa")
    # Gamma_u = signal/kappa, so kappa=2*median(signal) gives median Gamma=0.5.
    kappa = 2.0 * float(np.median(signals))

    direct_kappas = []
    for row in conformal_rows:
        scale, _ = state_scale(row["grad_norm"], scale_model)
        d = qconf * scale
        q_safe = target_rate_coeff(
            row["alpha_hat"], selected["eta_feasible"], d
        )
        if q_safe > 1e-12:
            value_grad_dot_g = (2.0 / rho) * row["grad_norm"] ** 2
            direct_kappas.append(value_grad_dot_g / (2.0 * q_safe))
    if not direct_kappas:
        raise RuntimeError("no target-demand states for direct-q HJB kappa")
    # Direct-q HJB: median demand state has unconstrained q equal to q_safe.
    kappa_direct = float(np.median(direct_kappas))
    return {
        "X": X,
        "G": G,
        "L": L,
        "rho": rho,
        "kappa": kappa,
        "kappa_direct": kappa_direct,
        "eta": selected["eta_feasible"],
        "qconf": qconf,
        "scale_model": scale_model,
        "selected": selected,
        "conformal_rows": conformal_rows,
        "test_rows": test_rows,
    }


def score_rapid(prep):
    rows = prep["test_rows"]
    eta = prep["eta"]
    rho = prep["rho"]
    kappa = prep["kappa"]
    qconf = prep["qconf"]
    scale_model = prep["scale_model"]

    counts = {
        "tested": 0,
        "bound_covered": 0,
        "robust_idle": 0,
        "hjb_false_on_robust_idle": 0,
        "hjb_saturated": 0,
        "hjb_nonincrease_violation": 0,
        "hjb_violation_when_bound_holds": 0,
        "filtered_target_violation": 0,
        "filtered_violation_when_assumptions_hold": 0,
        "filtered_authority_loss": 0,
        "safety_filter_active": 0,
        "hjb_dominates_safety": 0,
    }
    gammas = []
    q_hjb = []
    q_final = []
    for row in rows:
        scale, _ = state_scale(row["grad_norm"], scale_model)
        d = qconf * scale
        covered = row["error_parallel"] <= d + TOL
        vg = (2.0 / rho) * row["grad_norm"] ** 2
        h = hjb_gated_feedback(
            row["alpha_hat"], d, vg, kappa, gamma_max=1.0
        )
        f = hjb_with_target_filter(
            row["alpha_hat"],
            eta,
            d,
            vg,
            kappa,
            Q_MAX,
            gamma_max=1.0,
        )
        c_h = row["alpha_true"] - h["q_required"]
        c_f = row["alpha_true"] - f["q_applied"]
        robust_idle = h["robust_threat"] == 0.0
        hjb_bad = c_h > TOL
        filtered_bad = c_f > -eta + TOL

        counts["tested"] += 1
        counts["bound_covered"] += int(covered)
        counts["robust_idle"] += int(robust_idle)
        counts["hjb_false_on_robust_idle"] += int(
            robust_idle and h["q_required"] > 0.0
        )
        counts["hjb_saturated"] += int(h["gamma"] >= 1.0 - TOL)
        counts["hjb_nonincrease_violation"] += int(hjb_bad)
        counts["hjb_violation_when_bound_holds"] += int(covered and hjb_bad)
        counts["filtered_target_violation"] += int(filtered_bad)
        counts["filtered_violation_when_assumptions_hold"] += int(
            covered and not f["authority_loss"] and filtered_bad
        )
        counts["filtered_authority_loss"] += int(f["authority_loss"])
        counts["safety_filter_active"] += int(f["safety_filter_active"])
        counts["hjb_dominates_safety"] += int(
            f["q_hjb"] > f["q_safety"] + TOL
        )
        gammas.append(h["gamma"])
        q_hjb.append(h["q_required"])
        q_final.append(f["q_applied"])

    n = counts["tested"]
    return {
        **counts,
        "empirical_coverage": counts["bound_covered"] / n,
        "hjb_nonincrease_compliance": (
            1.0 - counts["hjb_nonincrease_violation"] / n
        ),
        "filtered_target_compliance": (
            1.0 - counts["filtered_target_violation"] / n
        ),
        "gamma_mean": float(np.mean(gammas)),
        "gamma_saturation_rate": counts["hjb_saturated"] / n,
        "q_hjb_mean": float(np.mean(q_hjb)),
        "q_hjb_max": float(np.max(q_hjb)),
        "q_final_mean": float(np.mean(q_final)),
        "q_final_max": float(np.max(q_final)),
    }


def score_bounded_rapid(prep):
    eta = prep["eta"]
    rho = prep["rho"]
    kappa = prep["kappa_direct"]
    qconf = prep["qconf"]
    scale_model = prep["scale_model"]
    counts = {
        "tested": 0,
        "bound_covered": 0,
        "dormant": 0,
        "false_on_dormant": 0,
        "lower_bound_active": 0,
        "upper_bound_active": 0,
        "authority_loss": 0,
        "target_violation": 0,
        "failure_when_bound_and_feasibility_hold": 0,
        "hjb_above_minimum": 0,
    }
    q_applied = []
    q_safe_all = []
    for row in prep["test_rows"]:
        scale, _ = state_scale(row["grad_norm"], scale_model)
        d = qconf * scale
        covered = row["error_parallel"] <= d + TOL
        vg = (2.0 / rho) * row["grad_norm"] ** 2
        out = safety_bounded_hjb_feedback(
            row["alpha_hat"],
            eta,
            d,
            vg,
            kappa,
            Q_MAX,
        )
        bad = row["alpha_true"] - out["q_applied"] > -eta + TOL
        counts["tested"] += 1
        counts["bound_covered"] += int(covered)
        counts["dormant"] += int(out["dormant"])
        counts["false_on_dormant"] += int(
            out["dormant"] and out["q_applied"] > 0.0
        )
        counts["lower_bound_active"] += int(out["lower_bound_active"])
        counts["upper_bound_active"] += int(out["upper_bound_active"])
        counts["authority_loss"] += int(out["authority_loss"])
        counts["target_violation"] += int(bad)
        counts["failure_when_bound_and_feasibility_hold"] += int(
            covered and out["feasible"] and bad
        )
        counts["hjb_above_minimum"] += int(
            out["q_applied"] > out["q_safe"] + TOL
        )
        q_applied.append(out["q_applied"])
        q_safe_all.append(out["q_safe"])

    n = counts["tested"]
    return {
        **counts,
        "empirical_coverage": counts["bound_covered"] / n,
        "target_compliance": 1.0 - counts["target_violation"] / n,
        "q_safe_mean": float(np.mean(q_safe_all)),
        "q_safe_max": float(np.max(q_safe_all)),
        "q_applied_mean": float(np.mean(q_applied)),
        "q_applied_max": float(np.max(q_applied)),
    }


def main():
    print("Gated HJB feedback validation", flush=True)
    grid = hamiltonian_grid_check()
    print("Hamiltonian", grid, flush=True)
    bounded_grid = bounded_hamiltonian_grid_check()
    print("Bounded Hamiltonian", bounded_grid, flush=True)
    prep = prepare_rapid()
    print(
        "RAPID calibration",
        f"coverage={prep['selected']['label']}",
        f"eta={prep['eta']:.6f}",
        f"rho={prep['rho']:.6f}",
        f"kappa={prep['kappa']:.6f}",
        f"kappa_direct={prep['kappa_direct']:.6f}",
        flush=True,
    )
    rapid = score_rapid(prep)
    print(json.dumps(rapid, indent=2), flush=True)
    bounded_rapid = score_bounded_rapid(prep)
    print("Bound-first HJB", json.dumps(bounded_rapid, indent=2), flush=True)

    output = {
        "law": {
            "robust_threat": "r=[alpha_hat+d_parallel(X)]_+",
            "hjb_gain": "Gamma*=clip(r*(nablaV.g)/(2*kappa),0,1)",
            "hjb_coefficient": "q_H=Gamma* r",
            "certified_composition": "q=max(q_H,[alpha_hat+d+eta]_+)",
            "value": "V=(2/rho)E",
            "kappa_calibration": (
                "median robust-need calibration state maps to Gamma=0.5"
            ),
        },
        "hamiltonian_grid": grid,
        "bounded_hamiltonian_grid": bounded_grid,
        "rapid_calibration": {
            "selected": prep["selected"],
            "rho": prep["rho"],
            "kappa": prep["kappa"],
            "kappa_direct": prep["kappa_direct"],
            "eta": prep["eta"],
            "q_max": Q_MAX,
            "k": K,
        },
        "rapid_heldout": rapid,
        "bound_first_rapid_heldout": bounded_rapid,
        "bound_first_law": {
            "q_safe": "[alpha_hat+d_parallel+eta]_+",
            "feasible_set": "{0} if q_safe=0, else [q_safe,q_max]",
            "q_unconstrained": "(nablaV.g)/(2*kappa)",
            "q_star": "clip(q_unconstrained,q_safe,q_max)",
        },
        "conclusion": (
            "The original fractional HJB is a correct cost optimizer but not "
            "a safety certificate. The bound-first HJB defines the safe set "
            "before optimization; it is the constrained Hamiltonian minimizer, "
            "exactly dormant, and satisfies the target whenever the projected "
            "error bound holds and q_safe<=q_max."
        ),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
