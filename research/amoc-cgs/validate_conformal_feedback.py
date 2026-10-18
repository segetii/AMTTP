"""State-dependent split-conformal uncertainty for closed-form feedback.

No RL and no policy fitting. A fixed OLS plant is fitted on year 1.
The shape of projected error is summarized by gradient-norm bins on year 1.
Year 2 calibrates one conformal multiplier. All later years are held out.

The script reports together:
  * empirical one-sided coverage of d_parallel(X)
  * target-rate and non-increase violations
  * actuator authority loss for q_max=1
  * failures on states where BOTH the error bound and authority assumptions hold
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigvalsh, inv

from gated_cdct import (
    alpha_from_residual,
    authority_limited_scaled,
    authority_limited_target,
    g_X,
)

HERE = Path(__file__).resolve().parent
DATA = HERE / "amoc_cgs_package" / "data" / "rapid_amoc_clean.csv"
OUT = HERE / "results" / "conformal_feedback_validation.json"
STATE_COLS = ["t_gs10", "t_ek10", "t_umo10"]
WARMUP_DAYS = 365
YEAR = 730
N_BINS = 6
SCALE_QUANTILE = 0.90
Q_MAX = 1.0
K = 0.25
TOL = 1e-11


def load_data():
    df = pd.read_csv(DATA, parse_dates=["date"]).dropna().reset_index(drop=True)
    warmup = df["date"].iloc[0] + pd.Timedelta(days=WARMUP_DAYS)
    skip = int((df["date"] >= warmup).values.argmax())
    return df.iloc[skip:].reset_index(drop=True)


def fit_plant(X):
    mu = X.mean(0)
    z = X - mu
    G = inv(np.cov(z, rowvar=False))
    M = np.linalg.lstsq(z[:-1], z[1:], rcond=None)[0].T
    L = M - np.eye(z.shape[1])
    A = L - 2.0 * G
    S = 0.5 * (A.T @ G + G @ A + (A.T @ G + G @ A).T)
    alpha_modes = eigvalsh(S, 4.0 * (G @ G))
    eta = max(1e-6, -0.5 * float(alpha_modes.max()))
    return mu, G, L, alpha_modes, eta


def transition_rows(X, start, stop, mu, G, L):
    """Rows for transition start indices [start, stop)."""
    rows = []
    for i in range(start, min(stop, len(X) - 1)):
        z = X[i] - mu
        dz = X[i + 1] - X[i]
        g = g_X(z, G)
        g2 = float(g @ g)
        if g2 <= 1e-12:
            continue
        a_hat, _, _, _ = alpha_from_residual(L @ z, g)
        a_true, _, _, _ = alpha_from_residual(dz, g)
        rows.append(
            {
                "i": i,
                "grad_norm": float(np.sqrt(g2)),
                "alpha_hat": float(a_hat),
                "alpha_true": float(a_true),
                "error_parallel": float(a_true - a_hat),
            }
        )
    return rows


def fit_state_scale(rows, n_bins=N_BINS):
    log_g = np.log(np.asarray([r["grad_norm"] for r in rows]) + 1e-15)
    edges = np.quantile(log_g, np.linspace(0.0, 1.0, n_bins + 1))
    # Strictly increasing internal edges for digitize.
    edges = np.unique(edges)
    if len(edges) < 3:
        edges = np.array([log_g.min() - 1.0, log_g.max() + 1.0])
    internal = edges[1:-1]
    ids = np.digitize(log_g, internal)
    global_scale = max(
        1e-8,
        float(
            np.quantile(
                np.abs([r["error_parallel"] for r in rows]),
                SCALE_QUANTILE,
            )
        ),
    )
    scales = []
    counts = []
    for b in range(len(internal) + 1):
        vals = np.abs(
            [
                r["error_parallel"]
                for r, bid in zip(rows, ids)
                if bid == b
            ]
        )
        counts.append(int(len(vals)))
        scales.append(
            max(
                1e-8,
                float(np.quantile(vals, SCALE_QUANTILE))
                if len(vals) >= 20
                else global_scale,
            )
        )
    return {
        "internal_edges_log_grad": internal,
        "scales": np.asarray(scales),
        "counts": counts,
        "global_scale": global_scale,
    }


def state_scale(grad_norm, model):
    b = int(
        np.digitize(
            np.log(float(grad_norm) + 1e-15),
            model["internal_edges_log_grad"],
        )
    )
    return float(model["scales"][b]), b


def conformal_quantile(scores, coverage):
    """Finite-sample split-conformal upper quantile."""
    x = np.sort(np.asarray(scores, dtype=float))
    rank = int(np.ceil((len(x) + 1) * coverage))
    idx = min(max(rank - 1, 0), len(x) - 1)
    return max(0.0, float(x[idx])), rank


def calibrate(rows, scale_model, coverages):
    scores = []
    for r in rows:
        scale, _ = state_scale(r["grad_norm"], scale_model)
        scores.append(r["error_parallel"] / scale)
    out = {}
    for c in coverages:
        q, rank = conformal_quantile(scores, c)
        out[f"{100*c:g}%"] = {
            "coverage_nominal": c,
            "score_quantile": q,
            "rank": rank,
        }
    qmax = max(0.0, float(np.max(scores)))
    out["calibration_max"] = {
        "coverage_nominal": len(scores) / (len(scores) + 1),
        "score_quantile": qmax,
        "rank": len(scores),
    }
    return out


def summarize_by_bin(records, n_bins):
    out = []
    for b in range(n_bins):
        rs = [r for r in records if r["bin"] == b]
        if not rs:
            continue
        out.append(
            {
                "bin": b,
                "n": len(rs),
                "coverage": float(np.mean([r["covered"] for r in rs])),
                "target_violation_rate": float(
                    np.mean([r["target_violation"] for r in rs])
                ),
                "scaled_violation_rate": float(
                    np.mean([r["scaled_violation"] for r in rs])
                ),
                "target_authority_rate": float(
                    np.mean([r["target_authority"] for r in rs])
                ),
                "scaled_authority_rate": float(
                    np.mean([r["scaled_authority"] for r in rs])
                ),
            }
        )
    return out


def evaluate(rows, scale_model, calibration, eta):
    output = {}
    n_bins = len(scale_model["scales"])
    for label, cal in calibration.items():
        qconf = cal["score_quantile"]
        records = []
        qt_req = []
        qt_app = []
        qs_req = []
        qs_app = []
        cert_t = []
        cert_s = []
        for r in rows:
            scale, b = state_scale(r["grad_norm"], scale_model)
            d = qconf * scale
            covered = r["error_parallel"] <= d + TOL
            target = authority_limited_target(
                r["alpha_hat"], eta, d, Q_MAX
            )
            scaled = authority_limited_scaled(
                r["alpha_hat"], K, d, Q_MAX
            )
            ct = r["alpha_true"] - target["q_applied"]
            cs = r["alpha_true"] - scaled["q_applied"]
            target_violation = ct > -eta + TOL
            scaled_violation = cs > TOL
            records.append(
                {
                    "bin": b,
                    "covered": covered,
                    "target_authority": target["authority_loss"],
                    "scaled_authority": scaled["authority_loss"],
                    "target_violation": target_violation,
                    "scaled_violation": scaled_violation,
                    "target_assumptions_hold_fail": bool(
                        covered
                        and not target["authority_loss"]
                        and target_violation
                    ),
                    "scaled_assumptions_hold_fail": bool(
                        covered
                        and not scaled["authority_loss"]
                        and scaled_violation
                    ),
                }
            )
            qt_req.append(target["q_required"])
            qt_app.append(target["q_applied"])
            qs_req.append(scaled["q_required"])
            qs_app.append(scaled["q_applied"])
            cert_t.append(target["eta_certified"])
            cert_s.append(scaled["eta_certified"])

        n = len(records)
        arr = lambda key: np.asarray([x[key] for x in records], dtype=float)
        output[label] = {
            **cal,
            "n": n,
            "empirical_coverage": float(np.mean(arr("covered"))),
            "target": {
                "violations": int(np.sum(arr("target_violation"))),
                "authority_loss": int(np.sum(arr("target_authority"))),
                "fail_when_assumptions_hold": int(
                    np.sum(arr("target_assumptions_hold_fail"))
                ),
                "active": int(np.sum(np.asarray(qt_app) > 0.0)),
                "q_required_mean": float(np.mean(qt_req)),
                "q_required_max": float(np.max(qt_req)),
                "q_applied_mean": float(np.mean(qt_app)),
                "eta_certified_p05": float(np.quantile(cert_t, 0.05)),
            },
            "threat_scaled": {
                "violations": int(np.sum(arr("scaled_violation"))),
                "authority_loss": int(np.sum(arr("scaled_authority"))),
                "fail_when_assumptions_hold": int(
                    np.sum(arr("scaled_assumptions_hold_fail"))
                ),
                "active": int(np.sum(np.asarray(qs_app) > 0.0)),
                "q_required_mean": float(np.mean(qs_req)),
                "q_required_max": float(np.max(qs_req)),
                "q_applied_mean": float(np.mean(qs_app)),
                "eta_certified_p05": float(np.quantile(cert_s, 0.05)),
            },
            "by_state_bin": summarize_by_bin(records, n_bins),
        }
    return output


def evaluate_rolling(
    rows, conformal_rows, scale_model, coverages, eta, window=YEAR
):
    """Online rolling conformal: every bound uses past residuals only."""
    initial_scores = []
    for r in conformal_rows:
        scale, _ = state_scale(r["grad_norm"], scale_model)
        initial_scores.append(r["error_parallel"] / scale)

    output = {}
    for coverage in coverages:
        scores = list(initial_scores[-window:])
        records = []
        qt_req, qt_app, qs_req, qs_app = [], [], [], []
        for r in rows:
            qconf, _ = conformal_quantile(scores, coverage)
            scale, b = state_scale(r["grad_norm"], scale_model)
            d = qconf * scale
            covered = r["error_parallel"] <= d + TOL
            target = authority_limited_target(
                r["alpha_hat"], eta, d, Q_MAX
            )
            scaled = authority_limited_scaled(
                r["alpha_hat"], K, d, Q_MAX
            )
            ct = r["alpha_true"] - target["q_applied"]
            cs = r["alpha_true"] - scaled["q_applied"]
            target_violation = ct > -eta + TOL
            scaled_violation = cs > TOL
            records.append(
                {
                    "bin": b,
                    "covered": covered,
                    "target_authority": target["authority_loss"],
                    "scaled_authority": scaled["authority_loss"],
                    "target_violation": target_violation,
                    "scaled_violation": scaled_violation,
                    "target_assumptions_hold_fail": bool(
                        covered
                        and not target["authority_loss"]
                        and target_violation
                    ),
                    "scaled_assumptions_hold_fail": bool(
                        covered
                        and not scaled["authority_loss"]
                        and scaled_violation
                    ),
                }
            )
            qt_req.append(target["q_required"])
            qt_app.append(target["q_applied"])
            qs_req.append(scaled["q_required"])
            qs_app.append(scaled["q_applied"])

            # Observe this transition only after its control decision.
            scores.append(r["error_parallel"] / scale)
            if len(scores) > window:
                scores.pop(0)

        n = len(records)
        arr = lambda key: np.asarray([x[key] for x in records], dtype=float)
        label = f"{100*coverage:g}%"
        output[label] = {
            "coverage_nominal": coverage,
            "window": window,
            "n": n,
            "empirical_coverage": float(np.mean(arr("covered"))),
            "target": {
                "violations": int(np.sum(arr("target_violation"))),
                "authority_loss": int(np.sum(arr("target_authority"))),
                "fail_when_assumptions_hold": int(
                    np.sum(arr("target_assumptions_hold_fail"))
                ),
                "active": int(np.sum(np.asarray(qt_app) > 0.0)),
                "q_required_mean": float(np.mean(qt_req)),
                "q_required_max": float(np.max(qt_req)),
                "q_applied_mean": float(np.mean(qt_app)),
            },
            "threat_scaled": {
                "violations": int(np.sum(arr("scaled_violation"))),
                "authority_loss": int(np.sum(arr("scaled_authority"))),
                "fail_when_assumptions_hold": int(
                    np.sum(arr("scaled_assumptions_hold_fail"))
                ),
                "active": int(np.sum(np.asarray(qs_app) > 0.0)),
                "q_required_mean": float(np.mean(qs_req)),
                "q_required_max": float(np.max(qs_req)),
                "q_applied_mean": float(np.mean(qs_app)),
            },
            "by_state_bin": summarize_by_bin(
                records, len(scale_model["scales"])
            ),
        }
    return output


def pareto_choice(results):
    """Choose highest coverage with zero authority, then lowest violations."""
    candidates = []
    for label, r in results.items():
        authority = (
            r["target"]["authority_loss"]
            + r["threat_scaled"]["authority_loss"]
        )
        candidates.append(
            (
                authority > 0,
                -r["empirical_coverage"],
                r["target"]["violations"]
                + r["threat_scaled"]["violations"],
                label,
            )
        )
    candidates.sort()
    return candidates[0][-1]


def select_joint_operating_point(
    calibration, scale_model, alpha_max, eta_natural
):
    """Highest fixed conformal level feasible for both laws at q_max."""
    feasible = []
    for label, cal in calibration.items():
        if label == "calibration_max":
            continue
        d_upper = cal["score_quantile"] * float(
            np.max(scale_model["scales"])
        )
        robust_rate_upper = float(alpha_max) + d_upper
        eta_feasible = max(
            0.0,
            min(float(eta_natural), Q_MAX - robust_rate_upper),
        )
        target_upper = max(robust_rate_upper + eta_feasible, 0.0)
        scaled_upper = (1.0 + K) * max(robust_rate_upper, 0.0)
        if (
            target_upper <= Q_MAX + TOL
            and scaled_upper <= Q_MAX + TOL
            and eta_feasible > 0.0
        ):
            feasible.append(
                {
                    "label": label,
                    "coverage_nominal": cal["coverage_nominal"],
                    "d_parallel_upper": d_upper,
                    "robust_rate_upper": robust_rate_upper,
                    "eta_natural": float(eta_natural),
                    "eta_feasible": eta_feasible,
                    "target_q_upper": target_upper,
                    "scaled_q_upper": scaled_upper,
                }
            )
    if not feasible:
        return None
    return max(feasible, key=lambda x: x["coverage_nominal"])


def main():
    print("State-dependent conformal feedback validation", flush=True)
    df = load_data()
    X = df[STATE_COLS].to_numpy(dtype=float)

    model_end = YEAR
    conformal_start = model_end
    conformal_end = conformal_start + YEAR
    test_start = conformal_end

    mu, G, L, alpha_modes, eta = fit_plant(X[:model_end])
    train_rows = transition_rows(X, 0, model_end - 1, mu, G, L)
    conformal_rows = transition_rows(
        X, conformal_start, conformal_end, mu, G, L
    )
    test_rows = transition_rows(X, test_start, len(X) - 1, mu, G, L)

    scale_model = fit_state_scale(train_rows)
    coverage_grid = [
        0.90,
        0.95,
        0.96,
        0.965,
        0.97,
        0.975,
        0.99,
        0.995,
    ]
    calibration = calibrate(conformal_rows, scale_model, coverage_grid)
    results = evaluate(test_rows, scale_model, calibration, eta)
    rolling = evaluate_rolling(
        test_rows,
        conformal_rows,
        scale_model,
        coverage_grid,
        eta,
    )
    choice = pareto_choice(results)
    rolling_choice = pareto_choice(rolling)
    joint = select_joint_operating_point(
        calibration, scale_model, float(alpha_modes.max()), eta
    )
    joint_result = None
    if joint is not None:
        label = joint["label"]
        joint_result = evaluate(
            test_rows,
            scale_model,
            {label: calibration[label]},
            joint["eta_feasible"],
        )[label]

    for label, r in results.items():
        print(
            label,
            f"cover={r['empirical_coverage']:.4f}",
            f"target(v={r['target']['violations']},"
            f"a={r['target']['authority_loss']})",
            f"scaled(v={r['threat_scaled']['violations']},"
            f"a={r['threat_scaled']['authority_loss']})",
            flush=True,
        )
    print("rolling", flush=True)
    for label, r in rolling.items():
        print(
            label,
            f"cover={r['empirical_coverage']:.4f}",
            f"target(v={r['target']['violations']},"
            f"a={r['target']['authority_loss']})",
            f"scaled(v={r['threat_scaled']['violations']},"
            f"a={r['threat_scaled']['authority_loss']})",
            flush=True,
        )

    assumptions_fail = sum(
        r["target"]["fail_when_assumptions_hold"]
        + r["threat_scaled"]["fail_when_assumptions_hold"]
        for r in results.values()
    )
    rolling_assumptions_fail = sum(
        r["target"]["fail_when_assumptions_hold"]
        + r["threat_scaled"]["fail_when_assumptions_hold"]
        for r in rolling.values()
    )
    output = {
        "method": {
            "model": "OLS year 1",
            "state_scale": (
                "six gradient-norm bins, 90th percentile absolute "
                "projected residual on year 1"
            ),
            "conformal": (
                "one-sided split conformal multiplier on year 2"
            ),
            "test": "all transitions after year 2",
            "q_max": Q_MAX,
            "k": K,
            "eta": float(eta),
            "alpha_modes": [float(x) for x in alpha_modes],
            "n_model_transitions": len(train_rows),
            "n_conformal_transitions": len(conformal_rows),
            "n_test_transitions": len(test_rows),
            "scale_bin_counts": scale_model["counts"],
            "scale_values": [float(x) for x in scale_model["scales"]],
        },
        "fixed_split_results": results,
        "rolling_results": rolling,
        "recommended_fixed_operating_point": choice,
        "recommended_rolling_operating_point": rolling_choice,
        "joint_authority_feasible_operating_point": joint,
        "joint_authority_feasible_heldout": joint_result,
        "assumption_consistency_failures": {
            "fixed": assumptions_fail,
            "rolling": rolling_assumptions_fail,
        },
        "coverage_statement": (
            "Finite-sample conformal coverage is exact only under "
            "exchangeability. RAPID is a time series, so the chronological "
            "test coverage reported here is empirical, not distribution-free."
        ),
        "authority_statement": (
            "Zero authority loss means required q stayed within q_max=1. "
            "No law can guarantee the target where its required q exceeds "
            "physical authority."
        ),
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("recommended fixed", choice, flush=True)
    print("recommended rolling", rolling_choice, flush=True)
    print("joint authority-feasible", joint, flush=True)
    if joint_result is not None:
        print(
            "joint heldout",
            f"cover={joint_result['empirical_coverage']:.4f}",
            f"target(v={joint_result['target']['violations']},"
            f"a={joint_result['target']['authority_loss']})",
            f"scaled(v={joint_result['threat_scaled']['violations']},"
            f"a={joint_result['threat_scaled']['authority_loss']})",
            flush=True,
        )
    print(
        "assumption consistency failures",
        assumptions_fail,
        rolling_assumptions_fail,
        flush=True,
    )
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
