# -*- coding: utf-8 -*-
"""
v64_way_forward.py — full moonshot-robustness program.

Phase A: leave-best-month-out stress + monthly attribution + rolling 12m Calmar
Phase B: three-book portfolio (Final + LowDD + geo_flip K=16) weight sweep
Phase C: post-moonshot overlays (derisk after +50% month, trailing cap)
Phase D: deployment tier recommendations

Usage:
  python v64_way_forward.py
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
from v62_dual_engine_blend import BAR, D_CHAMP, Q_CHAMP, V55_STACKS
from v63_dual_direction_blend import build_v36_geometry_books, run_godmode_champion
from v63_engine_b_geometry import GEO_FLIP_K, build_pnl_engine_equity
from v64_shared import (
    GATE_EX_BEST1_MIN,
    GATE_TOP1_PCT_MAX,
    apply_post_moonshot_overlay,
    apply_trailing_cap_overlay,
    blend_equities,
    passes_robustness_gates,
    robustness_bundle,
)

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

OUT = Path(OUT_DIR) / "v64_way_forward"

THREE_BOOK_GRID = [
    dict(id="three_book_50_30_20", w_final=0.50, w_lowdd=0.30, w_geo=0.20),
    dict(id="three_book_45_35_20", w_final=0.45, w_lowdd=0.35, w_geo=0.20),
    dict(id="three_book_40_40_20", w_final=0.40, w_lowdd=0.40, w_geo=0.20),
    dict(id="three_book_50_40_10", w_final=0.50, w_lowdd=0.40, w_geo=0.10),
    dict(id="three_book_50_30_10", w_final=0.50, w_lowdd=0.30, w_geo=0.10),
    dict(id="three_book_35_45_20", w_final=0.35, w_lowdd=0.45, w_geo=0.20),
]

V62_BLEND_CELLS = [
    dict(id="v62_champion_Final_Calmar_70", w={"V55_Final": 0.70, "V55_Calmar": 0.30}),
    dict(id="v62_Final_Calmar_50", w={"V55_Final": 0.50, "V55_Calmar": 0.50}),
    dict(id="v62_Final_LowDD_50", w={"V55_Final": 0.50, "V55_LowDD": 0.50}),
    dict(id="v62_Final_LowDD_40", w={"V55_Final": 0.40, "V55_LowDD": 0.60}),
    dict(id="v62_Final_LowDD_60", w={"V55_Final": 0.60, "V55_LowDD": 0.40}),
    dict(id="v62_Calmar_LowDD_50", w={"V55_Calmar": 0.50, "V55_LowDD": 0.50}),
]

OVERLAY_GRID = [
    dict(id="overlay_none", fn=None),
    dict(id="overlay_post_moon_50_k50_90d", fn=lambda eq: apply_post_moonshot_overlay(eq, gain_thresh=0.50, derisk_k=0.50, cooldown_days=90)),
    dict(id="overlay_post_moon_50_k30_90d", fn=lambda eq: apply_post_moonshot_overlay(eq, gain_thresh=0.50, derisk_k=0.30, cooldown_days=90)),
    dict(id="overlay_trail_12_k50", fn=lambda eq: apply_trailing_cap_overlay(eq, trail_dd=0.12, cap_k=0.50)),
    dict(id="overlay_trail_12_k30", fn=lambda eq: apply_trailing_cap_overlay(eq, trail_dd=0.12, cap_k=0.30)),
]


def build_godmode_engine_equities(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map) -> dict[str, pd.Series]:
    factor_R = build_factor_returns(df)
    Sigma_base, _, _sd, bdiag = build_sigma(factor_R, train_mask, df, D_CHAMP)
    engine_cache: dict = {}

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
                engine_cache[sname] = (unit, log_ann)

    eq_full: dict[str, pd.Series] = {}
    for sname, scfg in V55_STACKS.items():
        unit, log_ann = engine_cache[sname]
        eq_f, _, _ = v62b.run_single_engine(unit, log_ann, scfg, test_ts)
        eq_full[sname] = eq_f
    return eq_full


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print(BAR)
    print("  v64 WAY FORWARD — moonshot robustness + three-book + overlays")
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

    print("\n[1] Build equity curves ...")
    eq_god = build_godmode_engine_equities(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    eq_champion = run_godmode_champion(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    geo_books, _ = build_v36_geometry_books(df)
    eq_geo = build_pnl_engine_equity(geo_books, "geo_flip", GEO_FLIP_K)

    ref_index = eq_champion.index
    eq_map: dict[str, pd.Series] = {
        "V55_Final": eq_god["V55_Final"],
        "V55_Calmar": eq_god["V55_Calmar"],
        "V55_LowDD": eq_god["V55_LowDD"],
        "v62_champion": eq_champion,
        "geo_flip_K16": eq_geo,
    }

    portfolio_eq: dict[str, pd.Series] = {}
    for cell in V62_BLEND_CELLS:
        portfolio_eq[cell["id"]] = blend_equities(cell["w"], eq_map, ref_index)
    for cell in THREE_BOOK_GRID:
        w = {
            "V55_Final": cell["w_final"],
            "V55_LowDD": cell["w_lowdd"],
            "geo_flip_K16": cell["w_geo"],
        }
        portfolio_eq[cell["id"]] = blend_equities(w, eq_map, ref_index)

    all_eq: dict[str, pd.Series] = {}
    for k, eq in eq_map.items():
        all_eq[k] = eq[eq.index >= test_ts]
    for k, eq in portfolio_eq.items():
        all_eq[k] = eq[eq.index >= test_ts]

    # Phase A
    print("\n[2] Phase A — robustness stress (leave-best-month-out) ...")
    phase_a = []
    for label, eq in all_eq.items():
        row = robustness_bundle(eq, label)
        row["gates"] = passes_robustness_gates(row)
        phase_a.append(row)
        g = row["gates"]
        flag = " ** PASSES GATES" if g["passes_all"] else ""
        print(
            f"  {label:<28} Final=${row['final']:>11,.0f}  "
            f"ex-1=${row['ex_best_1_final']:>9,.0f}  "
            f"ex-3=${row['ex_best_3_final']:>9,.0f}  "
            f"top1={100*row['pct_profit_top1_month']:>5.1f}%  "
            f"medR12Cal={row['median_rolling_12m_calmar']:.2f}{flag}"
        )

    phase_a_sorted = sorted(phase_a, key=lambda r: r["ex_best_1_final"], reverse=True)

    # Phase B
    print("\n[3] Phase B — three-book vs champion (structural final) ...")
    phase_b = []
    for cell in THREE_BOOK_GRID:
        row = next(r for r in phase_a if r["id"] == cell["id"])
        phase_b.append({**cell, **{k: row[k] for k in (
            "final", "maxdd", "calmar", "ex_best_1_final", "ex_best_3_final",
            "pct_profit_top1_month", "median_monthly_return", "median_rolling_12m_calmar",
            "worst_year_return", "gates",
        )}})
    champ = next(r for r in phase_a if r["id"] == "v62_champion")
    print(f"\n  Champion ex-best-1: ${champ['ex_best_1_final']:,.0f}  top1={100*champ['pct_profit_top1_month']:.1f}%")
    for row in sorted(phase_b, key=lambda r: r["ex_best_1_final"], reverse=True):
        print(
            f"  {row['id']:<22} w=({row['w_final']:.0%},{row['w_lowdd']:.0%},{row['w_geo']:.0%})  "
            f"Final=${row['final']:,.0f}  ex-1=${row['ex_best_1_final']:,.0f}  "
            f"top1={100*row['pct_profit_top1_month']:.1f}%  "
            f"medMo={100*row['median_monthly_return']:.2f}%"
        )

    # Phase C
    print("\n[4] Phase C — post-moonshot overlays on shortlist ...")
    shortlist = [
        "v62_Final_LowDD_50",
        "three_book_50_30_20",
        "three_book_40_40_20",
        "v62_champion",
    ]
    phase_c = []
    for base_id in shortlist:
        base_eq = all_eq[base_id]
        for ov in OVERLAY_GRID:
            eq_ov = base_eq.copy() if ov["fn"] is None else ov["fn"](base_eq.copy())
            oid = f"{base_id}__{ov['id']}"
            row = robustness_bundle(eq_ov, oid)
            row["base_id"] = base_id
            row["overlay"] = ov["id"]
            row["gates"] = passes_robustness_gates(row)
            phase_c.append(row)
            print(
                f"  {oid:<52} Final=${row['final']:>10,.0f}  "
                f"ex-1=${row['ex_best_1_final']:>9,.0f}  MaxDD={row['maxdd']:.2%}"
            )

    # Phase D
    print("\n[5] Phase D — deployment recommendations ...")
    passing = [r for r in phase_a if r["gates"]["passes_all"]]
    best_structural = max(phase_a, key=lambda r: r["ex_best_1_final"])
    best_three = max(phase_b, key=lambda r: r["ex_best_1_final"])
    best_live_core = next(r for r in phase_a if r["id"] == "v62_Final_LowDD_50")
    overlay_candidates = [
        r for r in phase_c
        if r["base_id"] == "v62_Final_LowDD_50" and r["overlay"] != "overlay_none"
    ]
    overlay_best = max(overlay_candidates, key=lambda r: r["ex_best_1_final"]) if overlay_candidates else None

    deployment = dict(
        init=INIT,
        promotion_gates=dict(
            ex_best_1_min=GATE_EX_BEST1_MIN,
            top1_pct_max=GATE_TOP1_PCT_MAX,
        ),
        tiers=dict(
            research_champion=dict(
                id="v62_champion",
                role="Backtest headline / moonshot capture research",
                final=champ["final"],
                ex_best_1_final=champ["ex_best_1_final"],
                pct_top1_month=champ["pct_profit_top1_month"],
                note="Do NOT treat as expected live return. Single-month dominated.",
            ),
            live_core=dict(
                id=best_live_core["id"],
                role="Primary live allocation (70-80% capital)",
                final=best_live_core["final"],
                ex_best_1_final=best_live_core["ex_best_1_final"],
                maxdd=best_live_core["maxdd"],
                pct_top1_month=best_live_core["pct_profit_top1_month"],
                weights=next(c["w"] for c in V62_BLEND_CELLS if c["id"] == best_live_core["id"]),
            ),
            live_satellite=dict(
                id="V55_Final",
                role="Moonshot lottery leg (20-30% capital)",
                final=next(r["final"] for r in phase_a if r["id"] == "V55_Final"),
                note="Accept high variance; sized small vs core.",
            ),
            three_book_candidate=dict(
                id=best_three["id"],
                role="Alternative core if geometry baseline income matters",
                weights=dict(w_final=best_three["w_final"], w_lowdd=best_three["w_lowdd"], w_geo=best_three["w_geo"]),
                final=best_three["final"],
                ex_best_1_final=best_three["ex_best_1_final"],
                pct_top1_month=best_three["pct_profit_top1_month"],
            ),
            overlay_recommendation=overlay_best,
        ),
        configs_passing_all_gates=[r["id"] for r in passing],
        forward_validation=dict(
            paper_trade_months=6,
            review_metrics=[
                "rolling_90d_return",
                "dd_from_peak",
                "cb_halt_pct",
                "compare_to_ex_best_1_run_rate",
            ],
            flat_90d_is_normal=True,
            note="Post-moonshot plateau (0% last 90d) matches backtest; not a failure signal.",
        ),
    )

    print(f"\n  Live core recommendation : {deployment['tiers']['live_core']['id']}")
    print(f"    Final=${deployment['tiers']['live_core']['final']:,.0f}  "
          f"ex-best-1=${deployment['tiers']['live_core']['ex_best_1_final']:,.0f}")
    print(f"  Three-book candidate     : {deployment['tiers']['three_book_candidate']['id']}")
    print(f"  Passing all gates ({len(passing)}): {deployment['configs_passing_all_gates']}")

    payload = dict(
        periods=dict(oos_start=str(test_ts), oos_end=str(ref_index[-1])),
        phase_a_robustness=phase_a,
        phase_a_ranked_by_ex_best_1=[r["id"] for r in phase_a_sorted],
        phase_b_three_book=phase_b,
        phase_c_overlays=phase_c,
        phase_d_deployment=deployment,
        elapsed_s=round(time.time() - t0, 1),
    )

    out_json = OUT / "v64_way_forward.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)

    slim_a = pd.DataFrame([
        {k: r[k] for k in (
            "id", "final", "maxdd", "calmar", "ex_best_1_final", "ex_best_3_final",
            "ex_best_6_final", "pct_profit_top1_month", "median_monthly_return",
            "median_rolling_12m_calmar", "worst_year_return", "positive_month_frac_ex_best1",
        ) if k in r}
        for r in phase_a
    ])
    slim_a.to_csv(OUT / "robustness_summary.csv", index=False)

    print(f"\n  Saved → {out_json}")
    print(f"  Saved → {OUT / 'robustness_summary.csv'}")
    print(f"  Elapsed {payload['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
