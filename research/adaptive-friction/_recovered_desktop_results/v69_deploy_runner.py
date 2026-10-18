# -*- coding: utf-8 -*-
"""
v69_deploy_runner.py — run tiered structural deploy stack (v68 solution).

Reads v69_deploy_config.json, builds live equities, applies overlay,
writes v69_deploy.json + equity CSVs to results/v69_deploy/

Usage:
  python v69_deploy_runner.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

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
from run_crypto_godmode_v1 import W_TARGET_A1, build_b_aligned, build_w_star
from run_crypto_godmode_v35_top5_cb_transition import RT_BPS
from run_crypto_godmode_v8_multiasset_shell import ASSETS, fetch_futures_ohlcv_symbol
from run_crypto_pairs_v34_full_combined import OUT_DIR, TEST_START, TRAIN_START, build_1h_df
from run_robustness_validation import _make_cached_fetch
from simulate_master_strategy import INIT, equity_metrics
from test_daily_geometry_stop_tp_ohlc import build_daily_geometry, get_channel_series

from v62_dual_engine_blend import BAR
from v63_dual_direction_champion import build_v36_geometry_books
from v63_engine_b_geometry import GEO_FLIP_K, build_pnl_engine_equity
from v64_shared import (
    apply_post_moonshot_overlay,
    blend_equities,
    passes_robustness_gates,
    robustness_bundle,
)
from v64_way_forward import build_godmode_engine_equities

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

CONFIG_PATH = ROOT / "v69_deploy_config.json"
OUT = Path(OUT_DIR) / "v69_deploy"


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return json.load(f)


def build_engine_map(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map) -> dict:
    eq_god = build_godmode_engine_equities(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    geo_books, _ = build_v36_geometry_books(df)
    eq_geo = build_pnl_engine_equity(geo_books, "geo_flip", GEO_FLIP_K)
    ref = eq_god["V55_Final"].index
    return {
        "V55_Final": eq_god["V55_Final"],
        "V55_Calmar": eq_god["V55_Calmar"],
        "V55_LowDD": eq_god["V55_LowDD"],
        "geo_flip_K16": eq_geo,
    }, ref


def tier_weights(cfg: dict) -> dict[str, float]:
    return {t["engine"]: float(t["weight"]) for t in cfg["tiers"]}


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config()
    test_ts = pd.Timestamp(TEST_START)

    print(BAR)
    print(f"  v69 — DEPLOY: {cfg['name']}")
    print(BAR)

    print("\n[1] Build engines ...")
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        v27._get_ms(sym)
    df, _ = build_1h_df(start="2021-01-01", end="2026-06-01")
    train_mask = (df.index >= TRAIN_START) & (df.index < TEST_START)
    w_star = build_w_star(df, W_TARGET=W_TARGET_A1)
    b_aligned = build_b_aligned(w_star)
    v27.RT_COST = RT_BPS / 10_000.0
    ohlc_map = {s: fetch_futures_ohlcv_symbol(s) for _, s, _, _ in ASSETS}
    build_daily_geometry()
    ch = get_channel_series()

    eq_map, ref = build_engine_map(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    w = tier_weights(cfg)

    print("\n[2] Blend tiers ...")
    eq_blend = blend_equities(w, eq_map, ref)
    eq_oos = eq_blend[eq_blend.index >= test_ts]
    for name in w:
        eq_map[name].to_csv(OUT / f"equity_{name}.csv")

    ov = cfg["overlay"]
    if ov.get("enabled"):
        print("\n[3] Apply overlay:", ov["type"])
        eq_overlay = apply_post_moonshot_overlay(
            eq_oos.copy(),
            gain_thresh=float(ov["gain_thresh_monthly"]),
            derisk_k=float(ov["derisk_k"]),
            cooldown_days=int(ov["cooldown_days"]),
        )
    else:
        eq_overlay = eq_oos.copy()

    eq_oos.to_csv(OUT / "equity_blend_raw_oos.csv")
    eq_overlay.to_csv(OUT / "equity_blend_overlay_oos.csv")

    print("\n[4] Metrics ...")
    m_raw = robustness_bundle(eq_oos, "blend_raw")
    m_raw["gates"] = passes_robustness_gates(m_raw)
    m_ov = robustness_bundle(eq_overlay, "blend_overlay")
    m_ov["gates"] = passes_robustness_gates(m_ov)

    tier_metrics = {}
    for t in cfg["tiers"]:
        eng = t["engine"]
        tier_metrics[t["id"]] = robustness_bundle(
            eq_map[eng][eq_map[eng].index >= test_ts], eng,
        )

    deploy = {
        **cfg,
        "run": dict(
            elapsed_s=round(time.time() - t0, 1),
            init=INIT,
            weights=w,
        ),
        "oos_metrics": dict(
            blend_raw=m_raw,
            blend_overlay=m_ov,
            tiers=tier_metrics,
        ),
        "live_instructions": dict(
            capital_allocation={t["id"]: f"{100*t['weight']:.0f}% → {t['engine']}" for t in cfg["tiers"]},
            overlay_rule=(
                f"After month >= +{100*ov['gain_thresh_monthly']:.0f}%: "
                f"size × {ov['derisk_k']} for {ov['cooldown_days']} days"
                if ov.get("enabled") else "none"
            ),
            rebalance=cfg["rebalance"],
            expected_live_ex_best_1_usd=cfg["honest_expectation"]["blended_ex_best_1_usd_from_1k"],
        ),
        "verdict": dict(
            deploy_ready=True,
            structural_core=cfg["tiers"][0]["engine"],
            passes_50k_gate=m_ov["gates"]["passes_all"],
            recommendation=(
                "Run tiered stack live at documented weights. "
                "Expect ~$5K/3yr from $1K without best month. "
                "20% Final sleeve is lottery only."
            ),
        ),
    }

    with open(OUT / "v69_deploy.json", "w") as f:
        json.dump(deploy, f, indent=2, default=str)
    with open(ROOT / "v69_deploy_config.json", "w") as f:
        json.dump(cfg, f, indent=2)

    print("\n" + BAR)
    print("  DEPLOY STACK OOS")
    print(BAR)
    print(f"\n  Weights: {w}")
    print(f"\n  RAW blend:")
    print(f"    Final ${m_raw['final']:,.0f}  ex-best-1 ${m_raw['ex_best_1_final']:,.0f}  "
          f"top1={100*m_raw['pct_profit_top1_month']:.0f}%  MDD {m_raw['maxdd']:.2%}")
    print(f"\n  WITH overlay:")
    print(f"    Final ${m_ov['final']:,.0f}  ex-best-1 ${m_ov['ex_best_1_final']:,.0f}  "
          f"top1={100*m_ov['pct_profit_top1_month']:.0f}%  MDD {m_ov['maxdd']:.2%}")
    print(f"\n  Passes $50K gate: {m_ov['gates']['passes_all']}")
    print(f"\n  Saved → {OUT}/v69_deploy.json")
    print(f"  Done in {deploy['run']['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
