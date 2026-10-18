# -*- coding: utf-8 -*-
"""v63_dual_direction_champion.py — optional two-engine champion configs.

Recommendations implemented:
  1. Godmode-only baseline (β=1.0) — preserve $1.38M champion
  2. Tiny allocation diversifier: β=0.99 / 0.97 / 0.95 + geo_flip K=16 (v36 PnL book)
  3. DD-first: β=0.85 + geo_flip K=16
  4. Geometry godmode futures engine (standalone) + blends @ β=0.95 / 0.85

Usage:
  python v63_dual_direction_champion.py
  python v63_dual_direction_champion.py --config blend_95_pnl_geo_flip_k16
"""
from __future__ import annotations

import argparse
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
from run_crypto_godmode_v1 import W_TARGET_A1, build_b_aligned, build_w_star
from run_crypto_godmode_v35_top5_cb_transition import RT_BPS
from run_crypto_godmode_v8_multiasset_shell import ASSETS, fetch_futures_ohlcv_symbol
from run_crypto_pairs_v34_full_combined import OUT_DIR, TEST_START, TRAIN_START, build_1h_df
from run_robustness_validation import _make_cached_fetch
from simulate_master_strategy import equity_metrics
from test_daily_geometry_stop_tp_ohlc import build_daily_geometry, get_channel_series

import v62_dual_engine_blend as v62b
from v63_dual_direction_blend import BAR, GODMODE_ALPHA, run_godmode_champion, _big_win
from v62_dual_engine_blend import V55_STACKS
from v63_engine_b_geometry import (
    GEO_FLIP_K,
    build_geometry_godmode_unit,
    build_pnl_engine_equity,
)
from v63_dual_direction_blend import build_v36_geometry_books

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

OUT = Path(OUT_DIR) / "v63_dual_direction_champion"

CHAMPION_BASELINE = dict(
    final=1_376_599.0,
    maxdd=-0.2063,
    calmar=35.47,
)

CHAMPION_CONFIGS: list[dict] = [
    dict(
        id="godmode_only",
        desc="V55_Final×0.7 + V55_Calmar×0.3 wstar (champion baseline)",
        beta=1.0,
        b_type=None,
    ),
    dict(
        id="blend_99_pnl_geo_flip_k16",
        desc="β=0.99 godmode + 1% geo_flip K=16 v36 book",
        beta=0.99,
        b_type="pnl",
        variant="geo_flip",
        K=GEO_FLIP_K,
    ),
    dict(
        id="blend_97_pnl_geo_flip_k16",
        desc="β=0.97 godmode + 3% geo_flip K=16 v36 book",
        beta=0.97,
        b_type="pnl",
        variant="geo_flip",
        K=GEO_FLIP_K,
    ),
    dict(
        id="blend_95_pnl_geo_flip_k16",
        desc="β=0.95 godmode + 5% geo_flip K=16 v36 book (recommended diversifier)",
        beta=0.95,
        b_type="pnl",
        variant="geo_flip",
        K=GEO_FLIP_K,
    ),
    dict(
        id="blend_85_pnl_geo_flip_k16",
        desc="β=0.85 godmode + 15% geo_flip K=16 (DD-first)",
        beta=0.85,
        b_type="pnl",
        variant="geo_flip",
        K=GEO_FLIP_K,
    ),
    dict(
        id="geometry_godmode_strict_k10",
        desc="Standalone geometry godmode V55_Calmar k=10 strict direction",
        beta=0.0,
        b_type="geometry_godmode",
        direction_mode="strict",
        kappa_max=10,
        stack="V55_Calmar",
    ),
    dict(
        id="geometry_godmode_hybrid_k10",
        desc="Standalone geometry godmode hybrid (geom when fired else wstar)",
        beta=0.0,
        b_type="geometry_godmode",
        direction_mode="hybrid",
        kappa_max=10,
        stack="V55_Calmar",
    ),
    dict(
        id="blend_95_geom_godmode_strict",
        desc="β=0.95 godmode + 5% geometry godmode strict",
        beta=0.95,
        b_type="geometry_godmode",
        direction_mode="strict",
        kappa_max=10,
        stack="V55_Calmar",
    ),
    dict(
        id="blend_85_geom_godmode_strict",
        desc="β=0.85 godmode + 15% geometry godmode strict (DD-first futures)",
        beta=0.85,
        b_type="geometry_godmode",
        direction_mode="strict",
        kappa_max=10,
        stack="V55_Calmar",
    ),
]


def blend_equity(eq_a: pd.Series, eq_b: pd.Series, beta: float) -> pd.Series:
    if beta >= 1.0 - 1e-12:
        return eq_a.copy()
    if beta <= 1e-12:
        return eq_b.reindex(eq_a.index).ffill().bfill().copy()
    b = eq_b.reindex(eq_a.index).ffill().bfill()
    return eq_a * beta + b * (1.0 - beta)


def build_equity_for_config(cfg: dict, eq_god_full: pd.Series, geo_books: dict, geom_god_cache: dict) -> pd.Series:
    if cfg.get("b_type") is None or cfg.get("beta", 1.0) >= 1.0 - 1e-12:
        return eq_god_full.copy()
    if cfg["b_type"] == "pnl":
        eq_b = build_pnl_engine_equity(
            geo_books, cfg.get("variant", "geo_flip"), cfg.get("K", GEO_FLIP_K)
        )
        return blend_equity(eq_god_full, eq_b, cfg["beta"])
    cache_key = (cfg.get("direction_mode"), cfg.get("kappa_max"), cfg.get("stack"))
    eq_b = geom_god_cache[cache_key]
    if cfg.get("beta", 1.0) <= 1e-12:
        return eq_b.reindex(eq_god_full.index).ffill().bfill().copy()
    return blend_equity(eq_god_full, eq_b, cfg["beta"])


def run_geometry_godmode_engine(
    df,
    train_mask,
    test_ts,
    w_star,
    b_aligned,
    ch,
    ohlc_map,
    move_dir,
    *,
    kappa_max=10,
    direction_mode="strict",
    stack="V55_Calmar",
):
    unit, log_ann, kp_lbl = build_geometry_godmode_unit(
        df,
        train_mask,
        w_star,
        b_aligned,
        ch,
        ohlc_map,
        move_dir,
        kappa_max=kappa_max,
        direction_mode=direction_mode,
    )
    v62b._GEOM[kp_lbl] = v62b._GEOM.get(kp_lbl) or {}
    scfg = V55_STACKS[stack]
    eq_full, _, _ = v62b.run_single_engine(unit, log_ann, scfg, test_ts)
    return eq_full


def evaluate_config(
    cfg: dict,
    eq_god_full: pd.Series,
    geo_books: dict,
    move_dir: pd.Series,
    *,
    df,
    train_mask,
    test_ts,
    w_star,
    b_aligned,
    ch,
    ohlc_map,
    geom_god_cache: dict,
) -> dict:
    beta = cfg["beta"]
    b_type = cfg.get("b_type")

    if b_type is None or beta >= 1.0 - 1e-12:
        eq_full = eq_god_full.copy()
        engine_b_label = "none"
    elif b_type == "pnl":
        eq_b = build_pnl_engine_equity(
            geo_books, variant=cfg.get("variant", "geo_flip"), K=cfg.get("K", GEO_FLIP_K)
        )
        eq_full = blend_equity(eq_god_full, eq_b, beta)
        engine_b_label = f"pnl_{cfg.get('variant')}_K{cfg.get('K')}"
    elif b_type == "geometry_godmode":
        cache_key = (cfg.get("direction_mode"), cfg.get("kappa_max"), cfg.get("stack"))
        if cache_key not in geom_god_cache:
            geom_god_cache[cache_key] = run_geometry_godmode_engine(
                df,
                train_mask,
                test_ts,
                w_star,
                b_aligned,
                ch,
                ohlc_map,
                move_dir,
                kappa_max=cfg.get("kappa_max", 10),
                direction_mode=cfg.get("direction_mode", "strict"),
                stack=cfg.get("stack", "V55_Calmar"),
            )
        eq_b = geom_god_cache[cache_key]
        eq_full = blend_equity(eq_god_full, eq_b, beta)
        engine_b_label = f"geom_godmode_{cfg.get('direction_mode')}"
    else:
        raise ValueError(f"unknown b_type: {b_type}")

    eq = eq_full[eq_full.index >= test_ts]
    m = equity_metrics(eq, cfg["id"])
    vs = m["final"] - CHAMPION_BASELINE["final"]
    dd_delta = m["maxdd"] - CHAMPION_BASELINE["maxdd"]
    return {
        "id": cfg["id"],
        "desc": cfg.get("desc", ""),
        "beta": beta,
        "engine_b": engine_b_label,
        **m,
        "vs_champion_final": vs,
        "vs_champion_maxdd": dd_delta,
        "big_win": _big_win(m),
        "beats_champion_final": vs > 0,
        "beats_champion_dd": dd_delta > 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="", help="Run single config id only")
    args = ap.parse_args()

    configs = CHAMPION_CONFIGS
    if args.config:
        configs = [c for c in CHAMPION_CONFIGS if c["id"] == args.config]
        if not configs:
            raise SystemExit(f"Unknown config: {args.config}")

    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print(BAR)
    print("  v63 DUAL-DIRECTION CHAMPION — all recommended configs")
    print(f"  Baseline: ${CHAMPION_BASELINE['final']:,.0f} / {CHAMPION_BASELINE['maxdd']:.2%} / Cal {CHAMPION_BASELINE['calmar']:.2f}")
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

    print("\n[1] Engine A — godmode champion ...")
    eq_god_full = run_godmode_champion(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    eq_god = eq_god_full[eq_god_full.index >= test_ts]
    m_god = equity_metrics(eq_god, "godmode")
    print(
        f"  Final=${m_god['final']:,.0f}  MaxDD={m_god['maxdd']:.2%}  "
        f"Cal={m_god['calmar']:.2f}{'  ** BIG WIN' if _big_win(m_god) else ''}"
    )

    print("\n[2] Engine B legs — v36 PnL books + geometry godmode ...")
    geo_books, move_dir = build_v36_geometry_books(df)
    geom_god_cache: dict = {}

    print("\n[3] Evaluate champion configs ...")
    rows = []
    for cfg in configs:
        print(f"\n  --- {cfg['id']} ---")
        print(f"  {cfg.get('desc', '')}")
        row = evaluate_config(
            cfg,
            eq_god_full,
            geo_books,
            move_dir,
            df=df,
            train_mask=train_mask,
            test_ts=test_ts,
            w_star=w_star,
            b_aligned=b_aligned,
            ch=ch,
            ohlc_map=ohlc_map,
            geom_god_cache=geom_god_cache,
        )
        rows.append(row)
        tag = ""
        if row["beats_champion_final"]:
            tag = "  ** BEATS CHAMPION FINAL"
        elif row["vs_champion_final"] > -50_000:
            tag = "  ~ near champion"
        print(
            f"  Final=${row['final']:,.0f} ({row['vs_champion_final']:+,.0f})  "
            f"MaxDD={row['maxdd']:.2%} ({row['vs_champion_maxdd']:+.2%})  "
            f"Cal={row['calmar']:.2f}{tag}"
        )

    by_final = sorted(rows, key=lambda r: r["final"], reverse=True)
    by_dd = sorted(rows, key=lambda r: r["maxdd"], reverse=True)
    by_cal = sorted(rows, key=lambda r: r["calmar"], reverse=True)

    print("\n" + BAR)
    print("  RANKINGS")
    print(BAR)
    print("\n  Top by Final:")
    for r in by_final[:5]:
        print(f"    {r['id']:<35} ${r['final']:,.0f}  DD={r['maxdd']:.2%}  Cal={r['calmar']:.2f}")

    print("\n  Top by MaxDD (least negative):")
    for r in by_dd[:5]:
        print(f"    {r['id']:<35} DD={r['maxdd']:.2%}  Final=${r['final']:,.0f}")

    print("\n  Top by Calmar:")
    for r in by_cal[:5]:
        print(f"    {r['id']:<35} Cal={r['calmar']:.2f}  Final=${r['final']:,.0f}")

    beats = [r for r in rows if r["beats_champion_final"]]
    if beats:
        print(f"\n  Configs beating champion Final: {[b['id'] for b in beats]}")
    else:
        print("\n  No config beats godmode-only on Final — keep godmode_only as default champion.")
        near = min(rows, key=lambda r: abs(r["vs_champion_final"]))
        print(f"  Closest diversifier: {near['id']} ({near['vs_champion_final']:+,.0f})")

    dd_best = max(rows, key=lambda r: r["maxdd"])
    if dd_best["id"] != "godmode_only" and dd_best["maxdd"] > CHAMPION_BASELINE["maxdd"]:
        print(f"  DD-first pick: {dd_best['id']} (DD {dd_best['maxdd']:.2%} vs {CHAMPION_BASELINE['maxdd']:.2%})")

    payload = dict(
        champion_baseline=CHAMPION_BASELINE,
        godmode_alpha=GODMODE_ALPHA,
        geo_flip_K=GEO_FLIP_K,
        configs=CHAMPION_CONFIGS,
        results=rows,
        rankings=dict(
            by_final=[r["id"] for r in by_final],
            by_maxdd=[r["id"] for r in by_dd],
            by_calmar=[r["id"] for r in by_cal],
        ),
        recommended_default="godmode_only",
        recommended_diversifier="blend_99_pnl_geo_flip_k16",
        recommended_dd_first="blend_85_pnl_geo_flip_k16",
        elapsed_s=round(time.time() - t0, 1),
    )
    out_path = OUT / "champion_configs.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    print(f"\n  Saved → {out_path}")
    print(f"  Elapsed {payload['elapsed_s']:.1f}s")


def get_config(config_id: str) -> dict:
    for c in CHAMPION_CONFIGS:
        if c["id"] == config_id:
            return c
    raise KeyError(config_id)


if __name__ == "__main__":
    main()
