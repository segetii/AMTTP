# -*- coding: utf-8 -*-
"""
v65_geo_regime_analysis.py
==========================
1. Identify all OOS regimes (monthly taxonomy + composite)
2. Moonshot-stripped ODE re-simulation (unit masked → simulate_robust)
3. Scaled geometry income engine (K sweep + geo-heavy portfolios)

Usage:
  python v65_geo_regime_analysis.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))
for _p in (
    r"C:\Users\Administrator\Downloads\files (6)",
    r"C:\Users\Administrator\Downloads\updatedtrade",
):
    if Path(_p).is_dir():
        sys.path.insert(0, _p)

import run_crypto_godmode_v27_all_microstructure as v27
import run_crypto_pairs_v34_full_combined as _v34mod
from run_crypto_canonical_v4 import build_factor_returns
from run_crypto_godmode_v1 import W_TARGET_A1, build_b_aligned, build_w_star
from run_crypto_godmode_v35_top5_cb_transition import RT_BPS, build_sigma, theta_from
from run_crypto_godmode_v38_ito_tightcb import fisher_weight_noise_sqrt, regularise_sigma_g7
from run_crypto_godmode_v8_multiasset_shell import ASSETS, fetch_futures_ohlcv_symbol
from run_crypto_pairs_v34_full_combined import OUT_DIR, TEST_START, TRAIN_START, build_1h_df
from run_robustness_validation import _make_cached_fetch
from simulate_master_strategy import INIT, equity_metrics
from test_daily_geometry_stop_tp_ohlc import build_daily_geometry, get_channel_series
from v55_730k_robust_full import build_unit_for_sigma, compute_psi_star

import v62_dual_engine_blend as v62b
from v62_dual_engine_blend import BAR, D_CHAMP, GODMODE_ALPHA, Q_CHAMP, V55_STACKS
from v63_dual_direction_blend import GODMODE_ALPHA as CHAMP_ALPHA, build_move_dir_v69, build_v36_geometry_books
from v63_engine_b_geometry import apply_leverage
from v63_dual_direction_blend import equity_from_pnl_with_cb
from v64_shared import blend_equities
from v65_regimes import (
    cb_regime,
    composite_regime,
    identify_moonshot_months,
    market_regime,
    mask_series_by_months,
    monthly_profit_table,
    return_regime,
    robustness_row,
)

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

OUT = Path(OUT_DIR) / "v65_geo_regime_analysis"

GEO_K_SWEEP = [16, 32, 64, 96, 128, 192, 256, 384, 512]
GEO_PORTFOLIOS = [
    dict(id="geo_income_20", w_final=0.50, w_lowdd=0.30, w_geo=0.20, K=128),
    dict(id="geo_income_30", w_final=0.40, w_lowdd=0.30, w_geo=0.30, K=192),
    dict(id="geo_income_40", w_final=0.30, w_lowdd=0.30, w_geo=0.40, K=256),
    dict(id="geo_income_50", w_final=0.20, w_lowdd=0.20, w_geo=0.60, K=384),
    dict(id="geo_primary_60", w_final=0.15, w_lowdd=0.25, w_geo=0.60, K=512),
]

ENGINES_FOR_ODE = ["V55_Final", "V55_Calmar", "V55_LowDD", "v62_champion_blend"]


def build_engine_cache(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map):
    factor_R = build_factor_returns(df)
    Sigma_base, _, _sd, bdiag = build_sigma(factor_R, train_mask, df, D_CHAMP)
    cache: dict = {}

    for kappa_max in {V55_STACKS[s][0] for s in V55_STACKS}:
        kp_lbl = "None" if kappa_max is None else str(kappa_max)
        if kappa_max is None:
            Sigma_g7 = Sigma_base
        else:
            Sigma_g7, _ = regularise_sigma_g7(Sigma_base, float(kappa_max))
        theta_g7 = theta_from(b_aligned, train_mask, Sigma_g7, bdiag["budget"], Q_CHAMP)
        ps = compute_psi_star(Sigma_g7, theta_g7, b_aligned, train_mask)
        _, rank_Ix = fisher_weight_noise_sqrt(Sigma_g7)
        v62b._GEOM[kp_lbl] = dict(psi_star=ps, rank_Ix=rank_Ix)
        log_ann, unit = build_unit_for_sigma(
            df, train_mask, w_star, b_aligned, Sigma_g7, theta_g7, ch, ohlc_map,
        )
        for sname, scfg in V55_STACKS.items():
            if scfg[0] == kappa_max:
                cache[sname] = dict(unit=unit, log_ann=log_ann, scfg=scfg)
    return cache


def simulate_engine(cache_entry, test_ts):
    unit, log_ann, scfg = cache_entry["unit"], cache_entry["log_ann"], cache_entry["scfg"]
    eq_full, _, cb = v62b.run_single_engine(unit, log_ann, scfg, test_ts)
    return eq_full, cb, unit, log_ann


def simulate_masked_unit(cache_entry, test_ts, exclude_months: set[str]):
    unit, log_ann, scfg = cache_entry["unit"], cache_entry["log_ann"], cache_entry["scfg"]
    unit_m = mask_series_by_months(unit, exclude_months)
    eq_full, _, cb = v62b.run_single_engine(unit_m, log_ann, scfg, test_ts)
    return eq_full, cb, unit_m


def build_regime_table(
    eq: pd.Series,
    df: pd.DataFrame,
    cb: pd.Series,
    unit: pd.Series,
    log_ann: pd.DataFrame,
    move_dir: pd.Series,
    test_ts: pd.Timestamp,
) -> list[dict]:
    oos = eq.index >= test_ts
    eq_oos = eq[oos]
    mdf = monthly_profit_table(eq_oos)
    btc = df["ret_btc"].fillna(0.0)
    vol30 = btc.rolling(24 * 30).std() * np.sqrt(24 * 365)
    vol_med = float(vol30[oos].median())

    rows = []
    for row in mdf.itertuples():
        month = row.month
        m_start = pd.Timestamp(month + "-01")
        m_end = pd.Timestamp(row.month_end)
        mask = (eq_oos.index >= m_start) & (eq_oos.index <= m_end)
        if mask.sum() < 24:
            continue
        btc_30d = float((1 + btc.loc[mask]).prod() - 1.0)
        vol_m = float(vol30.loc[mask].mean()) if vol30.loc[mask].notna().any() else vol_med
        cb_pct = float(cb.reindex(eq_oos.index).loc[mask].fillna(0).mean())
        geo_pct = float((move_dir.reindex(eq_oos.index).loc[mask].fillna(0) != 0).mean())
        u = unit.reindex(eq_oos.index).loc[mask].fillna(0.0)
        ode = log_ann.reindex(eq_oos.index).loc[mask]
        unit_abs = float(u.abs().mean())
        unit_active = float((u.abs() > 1e-8).mean())
        ret_r = return_regime(float(row.return_pct))
        mkt_r = market_regime(btc_30d, vol_m, vol_med)
        cb_r = cb_regime(cb_pct)
        comp = composite_regime(ret_r, mkt_r, cb_r, geo_pct)
        rows.append(dict(
            month=month,
            return_pct=float(row.return_pct),
            profit=float(row.profit),
            return_regime=ret_r,
            market_regime=mkt_r,
            cb_regime=cb_r,
            composite_regime=comp,
            btc_30d_return=btc_30d,
            vol_30d=vol_m,
            cb_halt_pct=cb_pct,
            geo_active_pct=geo_pct,
            unit_abs_mean=unit_abs,
            unit_active_pct=unit_active,
            gamma_mean=float(ode["gamma"].mean()) if "gamma" in ode.columns else float("nan"),
            rhs_mean=float(ode["rhs_norm"].mean()) if "rhs_norm" in ode.columns else float("nan"),
            is_moonshot=ret_r == "MOONSHOT",
        ))
    return rows


def summarize_regimes(regime_rows: list[dict]) -> list[dict]:
    df = pd.DataFrame(regime_rows)
    out = []
    for col in ("return_regime", "market_regime", "cb_regime", "composite_regime"):
        for key, g in df.groupby(col):
            out.append(dict(
                axis=col,
                regime=key,
                n_months=int(len(g)),
                total_profit=float(g["profit"].sum()),
                avg_return_pct=float(g["return_pct"].mean()),
                pct_of_total_profit=float(g["profit"].sum() / df["profit"].sum()) if df["profit"].sum() > 0 else 0.0,
                avg_unit_active=float(g["unit_active_pct"].mean()),
                avg_geo_active=float(g["geo_active_pct"].mean()),
            ))
    return out


def ode_non_moonshot_analysis(
    cache,
    test_ts,
    moonshot_months: set[str],
    champ_alpha: float,
) -> dict:
    """Re-simulate with unit=0 in moonshot months (ODE log unchanged, execution masked)."""
    results = {}
    eq_parts = {}

    for sname in ("V55_Final", "V55_Calmar", "V55_LowDD"):
        eq_full, cb, unit_m = simulate_masked_unit(cache[sname], test_ts, moonshot_months)
        eq_oos = eq_full[eq_full.index >= test_ts]
        cb_oos = cb[cb.index >= test_ts]
        row = robustness_row(eq_oos, sname)
        row["ode_note"] = "unit zeroed in moonshot months; ODE path unchanged"
        row["cb_halt_pct"] = float(cb_oos.mean())
        results[sname] = row
        eq_parts[sname] = eq_full

    eq_champ_full = eq_parts["V55_Final"] * champ_alpha + eq_parts["V55_Calmar"] * (1 - champ_alpha)
    eq_champ = eq_champ_full[eq_champ_full.index >= test_ts]
    results["v62_champion_blend"] = robustness_row(eq_champ, "v62_champion_blend")

    # Also report full vs masked side by side
    for sname in ("V55_Final", "V55_Calmar", "V55_LowDD"):
        eq_full, _, _ = simulate_engine(cache[sname], test_ts)
        eq_oos = eq_full[eq_full.index >= test_ts]
        results[sname]["full_final"] = float(eq_oos.iloc[-1])
        results[sname]["structural_pct_of_full"] = (
            results[sname]["ex_moonshot_final"] / results[sname]["full_final"]
            if results[sname]["full_final"] > 0 else 0.0
        )

    results["v62_champion_blend"]["full_final"] = float(
        (eq_parts["V55_Final"] * champ_alpha + eq_parts["V55_Calmar"] * (1 - champ_alpha)).iloc[-1]
    )
    results["v62_champion_blend"]["structural_pct_of_full"] = (
        results["v62_champion_blend"]["ex_moonshot_final"] / results["v62_champion_blend"]["full_final"]
    )
    return results


def per_regime_ode_insight(regime_rows: list[dict], moonshot_months: set[str]) -> list[dict]:
    df = pd.DataFrame(regime_rows)
    df["moonshot"] = df["month"].isin(moonshot_months)
    insights = []
    for comp, g in df.groupby("composite_regime"):
        insights.append(dict(
            composite_regime=comp,
            n_months=int(len(g)),
            n_moonshot=int(g["moonshot"].sum()),
            avg_return_pct=float(g["return_pct"].mean()),
            total_profit=float(g["profit"].sum()),
            avg_unit_active=float(g["unit_active_pct"].mean()),
            avg_gamma=float(g["gamma_mean"].mean()),
            avg_geo_active=float(g["geo_active_pct"].mean()),
            action_hint=_regime_action_hint(comp),
        ))
    non_moon = df[~df["moonshot"]]
    insights.append(dict(
        composite_regime="ALL_NON_MOONSHOT",
        n_months=int(len(non_moon)),
        n_moonshot=0,
        avg_return_pct=float(non_moon["return_pct"].mean()) if len(non_moon) else 0.0,
        total_profit=float(non_moon["profit"].sum()),
        avg_unit_active=float(non_moon["unit_active_pct"].mean()) if len(non_moon) else 0.0,
        avg_gamma=float(non_moon["gamma_mean"].mean()) if len(non_moon) else 0.0,
        avg_geo_active=float(non_moon["geo_active_pct"].mean()) if len(non_moon) else 0.0,
        action_hint="Baseline structural path — size geo/LowDD here; keep Final as satellite",
    ))
    return insights


def _regime_action_hint(comp: str) -> str:
    hints = {
        "R1_MOONSHOT": "Lottery — cannot engineer reliably; accept as tail; derisk after",
        "R2_MOMENTUM_UP": "Final engine domain — wstar momentum aligned",
        "R3_QUIET_GEO_ACTIVE": "Geometry income domain — geo book should earn here",
        "R4_CB_PLATEAU": "LowDD leg should carry; Final often halted",
        "R5_STRESS": "Reduce gross; CB active; avoid adding direction risk",
        "R6_IDLE": "No edge either stack — minimal allocation OK",
        "R7_MIXED": "Diversify; no single engine dominates",
    }
    return hints.get(comp, "Review monthly")


def geo_k_sweep(geo_books: dict, test_ts: pd.Timestamp) -> list[dict]:
    rows = []
    base = geo_books["geo_flip"]
    for k in GEO_K_SWEEP:
        pnl = apply_leverage(base, k)
        eq_full, cb = equity_from_pnl_with_cb(pnl)
        eq = eq_full[eq_full.index >= test_ts]
        row = robustness_row(eq, f"geo_flip_K{k}")
        row["K"] = k
        row["cb_halt_pct"] = float(cb[cb.index >= test_ts].mean())
        rows.append(row)
    return rows


def build_geo_portfolios(
    eq_map: dict[str, pd.Series],
    geo_books: dict,
    ref_index: pd.Index,
    test_ts: pd.Timestamp,
    portfolios: list[dict],
) -> list[dict]:
    rows = []
    base = geo_books["geo_flip"]
    for cfg in portfolios:
        k = cfg["K"]
        eq_geo = build_pnl_engine_equity_from(base, k)
        w = {
            "V55_Final": cfg["w_final"],
            "V55_LowDD": cfg["w_lowdd"],
            "geo": 0.0,
        }
        eq_god = blend_equities(
            {"V55_Final": cfg["w_final"], "V55_LowDD": cfg["w_lowdd"]},
            eq_map,
            ref_index,
        )
        eq_geo_a = align_geo(eq_geo, ref_index)
        eq = eq_god * (1 - cfg["w_geo"]) + eq_geo_a * cfg["w_geo"]
        eq_t = eq[eq.index >= test_ts]
        row = robustness_row(eq_t, cfg["id"])
        row.update(dict(w_final=cfg["w_final"], w_lowdd=cfg["w_lowdd"], w_geo=cfg["w_geo"], K=k))
        rows.append(row)
    return rows


def build_pnl_engine_equity_from(base_pnl: pd.Series, k: float) -> pd.Series:
    pnl = apply_leverage(base_pnl, k)
    return equity_from_pnl_with_cb(pnl)[0]


def align_geo(eq_geo: pd.Series, ref_index: pd.Index) -> pd.Series:
    return eq_geo.reindex(ref_index).ffill().bfill()


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print(BAR)
    print("  v65 — REGIME MAP + MOONSHOT-STRIPPED ODE + GEO INCOME ENGINE")
    print(BAR)

    print("\n[0] Data ...")
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        v27._get_ms(sym)
    df, _ = build_1h_df(start="2021-01-01", end="2026-06-01")
    train_mask = np.asarray((df.index >= TRAIN_START) & (df.index < TEST_START))
    test_ts = pd.Timestamp(TEST_START)
    w_star = build_w_star(df, W_TARGET=W_TARGET_A1)
    b_aligned = build_b_aligned(w_star)
    v27.RT_COST = RT_BPS / 10_000.0
    ohlc_map = {s: fetch_futures_ohlcv_symbol(s) for _, s, _, _ in ASSETS}
    build_daily_geometry()
    ch = get_channel_series()

    print("\n[1] Build godmode engines + geometry book ...")
    cache = build_engine_cache(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    geo_books, dir_df = build_v36_geometry_books(df)
    move_dir = build_move_dir_v69(dir_df)

    eq_map = {}
    unit_map = {}
    log_map = {}
    cb_map = {}
    for sname in V55_STACKS:
        eq_f, cb, unit, log_ann = simulate_engine(cache[sname], test_ts)
        eq_map[sname] = eq_f
        unit_map[sname] = unit
        log_map[sname] = log_ann
        cb_map[sname] = cb

    eq_champ_full = eq_map["V55_Final"] * CHAMP_ALPHA + eq_map["V55_Calmar"] * (1 - CHAMP_ALPHA)
    eq_champ = eq_champ_full[eq_champ_full.index >= test_ts]

    moonshot_months = set(identify_moonshot_months(eq_champ))
    print(f"  Moonshot months identified: {sorted(moonshot_months)}")

    # ── Section 1: Regime identification ─────────────────────────────────────
    print("\n[2] Regime identification (all OOS months, champion path) ...")
    regime_rows = build_regime_table(
        eq_champ_full, df, cb_map["V55_Final"], unit_map["V55_Final"], log_map["V55_Final"],
        move_dir, test_ts,
    )
    regime_summary = summarize_regimes(regime_rows)

    print(f"\n  {'Month':<8} {'Ret':>8} {'ReturnReg':<12} {'Market':<14} {'Composite':<18} {'Geo%':>6}")
    print("  " + "-" * 78)
    for r in regime_rows:
        print(
            f"  {r['month']:<8} {100*r['return_pct']:>7.1f}% {r['return_regime']:<12} "
            f"{r['market_regime']:<14} {r['composite_regime']:<18} {100*r['geo_active_pct']:>5.1f}%"
        )

    print("\n  Composite regime profit share:")
    comp_df = pd.DataFrame([x for x in regime_summary if x["axis"] == "composite_regime"])
    for _, r in comp_df.sort_values("pct_of_total_profit", ascending=False).iterrows():
        print(
            f"    {r['regime']:<20} n={r['n_months']:>2}  "
            f"profit_share={100*r['pct_of_total_profit']:>5.1f}%  "
            f"avg_ret={100*r['avg_return_pct']:>6.1f}%  geo={100*r['avg_geo_active']:>4.1f}%"
        )

    # ── Section 2: Moonshot-stripped ODE re-simulation ───────────────────────
    print("\n[3] Moonshot-stripped ODE (unit=0 in moonshot months, re-simulate) ...")
    ode_struct = ode_non_moonshot_analysis(cache, test_ts, moonshot_months, CHAMP_ALPHA)
    regime_insights = per_regime_ode_insight(regime_rows, moonshot_months)

    print(f"\n  {'Engine':<22} {'Full Final':>12} {'Structural':>12} {'Struct%':>8} {'Top1%':>7}")
    print("  " + "-" * 68)
    for sname in ("V55_Final", "V55_Calmar", "V55_LowDD", "v62_champion_blend"):
        r = ode_struct[sname]
        print(
            f"  {sname:<22} ${r['full_final']:>10,.0f}  ${r['ex_moonshot_final']:>10,.0f}  "
            f"{100*r['structural_pct_of_full']:>7.2f}%  {100*r['pct_profit_top1_month']:>6.1f}%"
        )

    print("\n  Per-regime ODE insight (what to do next):")
    for ins in sorted(regime_insights, key=lambda x: x.get("total_profit", 0), reverse=True):
        if ins["composite_regime"] == "ALL_NON_MOONSHOT":
            continue
        print(f"    {ins['composite_regime']:<22} profit=${ins['total_profit']:,.0f}  → {ins['action_hint']}")

    # ── Section 3: Geo income engine ─────────────────────────────────────────
    print("\n[4] Geometry income engine — K sweep ...")
    k_rows = geo_k_sweep(geo_books, test_ts)
    print(f"  {'K':>5} {'Final':>12} {'Struct':>12} {'Top1%':>7} {'MedMo%':>8}")
    for r in k_rows:
        print(
            f"  {r['K']:>5} ${r['final']:>10,.0f}  ${r['ex_moonshot_final']:>10,.0f}  "
            f"{100*r['pct_profit_top1_month']:>6.1f}%  {100*r['median_monthly_return']:>7.2f}%"
        )

    best_k_row = min(k_rows, key=lambda r: r["pct_profit_top1_month"])
    print(f"\n  Lowest concentration K: {best_k_row['K']} (top1={100*best_k_row['pct_profit_top1_month']:.1f}%)")

    print("\n[5] Geo-heavy portfolios ...")
    geo_ports = build_geo_portfolios(eq_map, geo_books, eq_champ_full.index, test_ts, GEO_PORTFOLIOS)
    print(f"  {'ID':<18} {'w(F,L,G)':<16} {'K':>4} {'Final':>11} {'Struct':>11} {'Top1%':>7}")
    for r in geo_ports:
        w = f"{r['w_final']:.0%},{r['w_lowdd']:.0%},{r['w_geo']:.0%}"
        print(
            f"  {r['id']:<18} {w:<16} {r['K']:>4} ${r['final']:>9,.0f}  "
            f"${r['ex_moonshot_final']:>9,.0f}  {100*r['pct_profit_top1_month']:>6.1f}%"
        )

    best_geo = max(geo_ports, key=lambda r: r["ex_moonshot_final"])
    best_balanced = min(geo_ports, key=lambda r: abs(r["pct_profit_top1_month"] - 0.35))

    # Recommendations
    recommendations = dict(
        moonshot_months=sorted(moonshot_months),
        structural_truth=dict(
            champion_full=ode_struct["v62_champion_blend"]["full_final"],
            champion_structural=ode_struct["v62_champion_blend"]["ex_moonshot_final"],
            champion_structural_pct=ode_struct["v62_champion_blend"]["structural_pct_of_full"],
            note="Structural = ODE re-sim with unit zeroed in moonshot months",
        ),
        next_steps=[
            "Size V55_Final as 15-25% satellite only; structural ODE path ~0.2% of headline on champion",
            f"Deploy geometry at K={best_k_row['K']}+ with 30-40% weight in R3_QUIET_GEO_ACTIVE months",
            f"Use {best_geo['id']} or {best_balanced['id']} as income core vs moonshot hunter",
            "In R4_CB_PLATEAU months lean on V55_LowDD; Final often CB-halted",
            "Do not expect R1_MOONSHOT to repeat — conditional derisk after any month >50%",
        ],
        best_geo_k=int(best_k_row["K"]),
        best_geo_portfolio=best_geo["id"],
        best_balanced_geo_portfolio=best_balanced["id"],
    )

    payload = dict(
        moonshot_months=sorted(moonshot_months),
        regime_monthly=regime_rows,
        regime_summary=regime_summary,
        ode_structural=ode_struct,
        regime_ode_insights=regime_insights,
        geo_k_sweep=k_rows,
        geo_portfolios=geo_ports,
        recommendations=recommendations,
        elapsed_s=round(time.time() - t0, 1),
    )

    out_json = OUT / "v65_analysis.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    pd.DataFrame(regime_rows).to_csv(OUT / "regime_monthly.csv", index=False)
    pd.DataFrame(regime_summary).to_csv(OUT / "regime_summary.csv", index=False)
    pd.DataFrame(k_rows + geo_ports).to_csv(OUT / "geo_income_summary.csv", index=False)

    print("\n" + BAR)
    print("  RECOMMENDATIONS")
    print(BAR)
    for step in recommendations["next_steps"]:
        print(f"  • {step}")
    print(f"\n  Saved → {out_json}")
    print(f"  Elapsed {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
