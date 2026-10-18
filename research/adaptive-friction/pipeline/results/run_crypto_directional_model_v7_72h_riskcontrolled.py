"""
run_crypto_directional_model_v7_72h_riskcontrolled.py
=====================================================
V7: 72h signed-edge regression with explicit drawdown control.

Key upgrades over v6:
- Horizon-aware volatility sizing for 72h returns (scale by sqrt(72/24)).
- Dynamic drawdown throttle in execution loop.
- Gross-cap sweep to enforce practical risk bounds.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_crypto_directional_model_v3_tbml import (
    DATA_PATH,
    TEST_START,
    TARGET_DAILY_VOL,
    TC_BPS,
    MAX_GROSS,
    build_features,
    signed_sharpe,
)

OUT_DIR = Path(__file__).parent / "directional_model_v7_72h_riskcontrolled"

HORIZON_H = 72
HORIZON_SCALE = np.sqrt(HORIZON_H / 24.0)
TRAIN_START = pd.Timestamp("2021-01-01")
MIN_TRAIN_DAYS = 365
MAX_TRAIN_DAYS = 900
REFIT_EVERY_DAYS = 30


def clip_step(pos: pd.Series, max_step: float) -> pd.Series:
    out = np.zeros(len(pos), dtype=float)
    prev = 0.0
    for i, x in enumerate(pos.fillna(0.0).values):
        d = np.clip(x - prev, -max_step, max_step)
        prev += d
        out[i] = prev
    return pd.Series(out, index=pos.index)


def make_panel(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    feat = build_features(df)
    idx = feat.index[feat.index.hour == 0]

    X = feat.loc[idx].copy()
    side = np.sign(feat["mom_168"].fillna(0.0)).replace(0.0, 1.0).reindex(idx)

    fwd = df["ret_eth"].fillna(0.0).rolling(HORIZON_H).sum().shift(-HORIZON_H).reindex(idx)
    y = side * fwd
    return X, side, fwd, y


def baseline_position(X: pd.DataFrame, side: pd.Series, gross_cap: float) -> pd.Series:
    vol_h = (X["vol_24"] * HORIZON_SCALE).replace(0.0, np.nan)
    vol_scale = (TARGET_DAILY_VOL / vol_h).clip(upper=1.0).fillna(0.0)
    cap = min(float(MAX_GROSS), float(gross_cap))
    return (side * vol_scale).clip(-cap, cap)


def risk_gate(X: pd.DataFrame, feat_hourly: pd.DataFrame) -> pd.Series:
    idx = X.index
    vr = X["vol_regime"].fillna(1.0).clip(0.8, 2.5)
    fz = feat_hourly["funding_z"].reindex(idx).fillna(0.0).clip(-3, 3)
    crowd = feat_hourly["x_toplsr_oi"].reindex(idx).fillna(0.0).clip(-3, 3)

    g_regime = (1.0 / vr).clip(0.45, 1.0)
    g_carry = (1.0 - 0.2 * fz.abs()).clip(0.5, 1.0)
    g_crowd = (1.0 - 0.2 * crowd.abs()).clip(0.5, 1.0)
    return (g_regime * g_carry * g_crowd).clip(0.35, 1.0)


def simulate_with_dd_throttle(
    pos: pd.Series,
    ret: pd.Series,
    gross_cap: float,
    dd_soft: float,
    dd_hard: float,
) -> pd.DataFrame:
    idx = pos.index[pos.index >= TEST_START]
    ret_s = ret.reindex(idx).fillna(0.0).clip(lower=-0.99)
    cap = min(float(MAX_GROSS), float(gross_cap))

    eq = 100_000.0
    peak = 100_000.0
    prev_pos = 0.0
    rows = []

    for t in idx:
        raw_pos = float(np.clip(pos.loc[t], -cap, cap))
        dd_now = eq / peak - 1.0

        if dd_now <= dd_hard:
            throttle = 0.0
        elif dd_now <= dd_soft:
            throttle = 0.25
        else:
            throttle = 1.0

        p = raw_pos * throttle
        to = abs(p - prev_pos)
        nr = p * float(ret_s.loc[t]) - to * (TC_BPS / 10_000.0)
        nr = float(np.clip(np.nan_to_num(nr, nan=0.0, posinf=0.0, neginf=-0.999), -0.999, 10.0))
        eq = eq * (1.0 + nr)
        if not np.isfinite(eq):
            eq = rows[-1]["equity"] if rows else 100_000.0

        peak = max(peak, eq)
        rows.append({"ts": t, "position": p, "turnover": to, "ret": float(ret_s.loc[t]), "net_return": nr, "equity": eq})
        prev_pos = p

    out = pd.DataFrame(rows).set_index("ts")
    return out


def metrics(pred: pd.DataFrame, name: str) -> dict:
    eq = pred["equity"]
    dd = eq / eq.cummax() - 1.0
    years = len(pred) / 365.25
    cagr = (eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0 if years > 0 else np.nan
    ys = pred.groupby(pred.index.year)["net_return"].apply(signed_sharpe)
    return {
        "variant": name,
        "final": float(eq.iloc[-1]),
        "cagr": float(cagr),
        "sharpe": signed_sharpe(pred["net_return"]),
        "maxdd": float(dd.min()),
        "calmar": float(cagr / abs(dd.min())) if dd.min() < 0 else np.nan,
        "avg_turnover": float(pred["turnover"].mean()),
        "positive_years": int((ys > 0).sum()),
    }


def objective(m: dict) -> float:
    cal = 0.0 if not np.isfinite(m["calmar"]) else m["calmar"]
    cg = 0.0 if not np.isfinite(m["cagr"]) else m["cagr"]
    dd_pen = max(0.0, abs(m["maxdd"]) - 0.25)
    return float(m["sharpe"] + 0.5 * cal + 0.15 * cg - 0.25 * m["avg_turnover"] - 1.25 * dd_pen)


def walk_forward_positions(
    X: pd.DataFrame,
    side: pd.Series,
    y: pd.Series,
    base_pos: pd.Series,
    risk_g: pd.Series,
    alpha: float,
    edge_cut: float,
    floor: float,
    step_limit: float,
    gross_cap: float,
) -> pd.Series:
    pos = pd.Series(0.0, index=X.index)
    last_refit = None
    mdl: Pipeline | None = None
    cap = min(float(MAX_GROSS), float(gross_cap))

    for t in X.index:
        if t < TEST_START:
            continue
        train_mask = (
            (X.index >= TRAIN_START)
            & (X.index < t - pd.Timedelta(hours=HORIZON_H))
            & y.notna()
        )
        tr_idx = X.index[train_mask]
        if len(tr_idx) > MAX_TRAIN_DAYS:
            tr_idx = tr_idx[-MAX_TRAIN_DAYS:]
        if len(tr_idx) < MIN_TRAIN_DAYS:
            continue

        if mdl is None or (t - last_refit).days >= REFIT_EVERY_DAYS:
            xtr = X.loc[tr_idx]
            keep = [c for c in xtr.columns if xtr[c].notna().any()]
            if len(keep) < 4:
                continue
            mdl = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ])
            mdl.fit(xtr[keep], y.loc[tr_idx])
            mdl.keep_cols_ = keep  # type: ignore[attr-defined]
            last_refit = t

        keep = mdl.keep_cols_  # type: ignore[attr-defined]
        yhat = float(mdl.predict(X.loc[[t], keep])[0])

        conf = float(np.clip((yhat - edge_cut) / (0.015 + edge_cut), 0.0, 1.0))

        risk_leg = side.loc[t] * conf * abs(base_pos.loc[t]) * risk_g.loc[t]
        blended = floor * base_pos.loc[t] + (1.0 - floor) * risk_leg
        pos.loc[t] = float(np.clip(blended, -cap, cap))

    pos = clip_step(pos.ewm(span=3, adjust=False).mean(), max_step=step_limit)
    return pos.clip(-cap, cap)


def print_table(rows: list[dict], title: str) -> None:
    print(f"\n=== {title} ===")
    print(f"{'variant':<36}{'final$':>11}{'sharpe':>8}{'cagr':>8}{'maxdd':>8}{'calmar':>9}{'t/o':>8}{'+yrs':>6}")
    print("-" * 106)
    for r in rows:
        print(
            f"{r['variant']:<36}{r['final']:>11,.0f}{r['sharpe']:>8.3f}{r['cagr']*100:>7.2f}%"
            f"{r['maxdd']*100:>7.2f}%{r['calmar']:>9.3f}{r['avg_turnover']:>8.4f}{r['positive_years']:>6d}"
        )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(DATA_PATH).sort_index()

    X, side, fwd72, y = make_panel(df)
    feat_hourly = build_features(df)
    rg = risk_gate(X, feat_hourly)

    rows = []
    preds = {}

    baseline_best = None
    baseline_pred_best = None
    for gross_cap in (0.25, 0.35, 0.50):
        bpos = baseline_position(X, side, gross_cap=gross_cap)
        bpred = simulate_with_dd_throttle(bpos, fwd72, gross_cap=gross_cap, dd_soft=-0.14, dd_hard=-0.22)
        bm = metrics(bpred, f"z_baseline_mom_72h_gc{gross_cap:.2f}")
        bm.update(gross_cap=gross_cap)
        if baseline_best is None or bm["sharpe"] > baseline_best["sharpe"]:
            baseline_best = bm
            baseline_pred_best = bpred

    assert baseline_best is not None
    assert baseline_pred_best is not None
    m_base = baseline_best
    pred_base = baseline_pred_best

    for alpha in (1.0, 3.0, 10.0):
        for edge_cut in (0.0005, 0.0015, 0.0030):
            for floor in (0.55, 0.70, 0.85):
                for step in (0.08, 0.12, 0.18):
                    for gross_cap in (0.25, 0.35, 0.50):
                        name = f"v7_a{alpha}_e{edge_cut:.4f}_f{floor:.2f}_s{step:.2f}_g{gross_cap:.2f}"
                        base_pos = baseline_position(X, side, gross_cap=gross_cap)
                        pos = walk_forward_positions(
                            X,
                            side,
                            y,
                            base_pos,
                            rg,
                            alpha=alpha,
                            edge_cut=edge_cut,
                            floor=floor,
                            step_limit=step,
                            gross_cap=gross_cap,
                        )
                        pred = simulate_with_dd_throttle(
                            pos,
                            fwd72,
                            gross_cap=gross_cap,
                            dd_soft=-0.14,
                            dd_hard=-0.22,
                        )
                        m = metrics(pred, name)
                        m.update(alpha=alpha, edge_cut=edge_cut, floor=floor, step=step, gross_cap=gross_cap)
                        m["score"] = objective(m)
                        rows.append(m)
                        preds[name] = pred

    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT_DIR / "sweep_candidates.csv", index=False)

    feasible = sweep[
        (sweep["positive_years"] >= 3)
        & (sweep["maxdd"] >= -0.25)
        & (sweep["avg_turnover"] <= m_base["avg_turnover"])
    ]

    if feasible.empty:
        best = sweep.sort_values(["score", "sharpe"], ascending=False).iloc[0]
        deployable = False
        reason = "No candidate met all feasibility constraints."
    else:
        best = feasible.sort_values(["score", "sharpe"], ascending=False).iloc[0]
        deployable = True
        reason = "Best feasible candidate selected."

    chosen = best["variant"]
    pred_chosen = preds[chosen]
    m_chosen = next(r for r in rows if r["variant"] == chosen)

    pred_chosen.to_csv(OUT_DIR / "v7_chosen_predictions.csv")
    pred_base.to_csv(OUT_DIR / "z_baseline_predictions.csv")

    summary_rows = [m_chosen, m_base]
    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "summary.csv", index=False)
    (OUT_DIR / "summary.json").write_text(json.dumps(summary_rows, indent=2))

    yearly = pd.concat([
        pred_chosen.groupby(pred_chosen.index.year)["net_return"].apply(signed_sharpe).rename("chosen"),
        pred_base.groupby(pred_base.index.year)["net_return"].apply(signed_sharpe).rename("baseline"),
    ], axis=1)
    yearly.to_csv(OUT_DIR / "yearly_metrics.csv")

    decision = {
        "deployable": deployable,
        "selected_variant": chosen if deployable else None,
        "fallback": None if deployable else "canonical_tanh_momentum",
        "reason": reason,
        "chosen_metrics": m_chosen,
        "baseline_metrics": m_base,
        "constraints": {
            "positive_years_min": 3,
            "maxdd_min": -0.25,
            "turnover_max": m_base["avg_turnover"],
        },
    }
    (OUT_DIR / "deployment_decision.json").write_text(json.dumps(decision, indent=2))

    print_table(summary_rows, "v7 chosen vs 72h baseline")
    print("\nDeployment decision:", json.dumps(decision, indent=2))


if __name__ == "__main__":
    main()
