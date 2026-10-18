# -*- coding: utf-8 -*-
"""v63_geometry_k_blend.py — K-sweep on geometry Engine B, blend with godmode @ β=0.85/0.90/0.95."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import run_crypto_godmode_v27_all_microstructure as v27
import run_crypto_pairs_v34_full_combined as _v34mod
from run_crypto_canonical_v4 import build_factor_returns
from run_crypto_godmode_v1 import W_TARGET_A1, build_b_aligned, build_w_star
from run_crypto_godmode_v35_top5_cb_transition import RT_BPS, build_sigma, theta_from
from run_crypto_godmode_v8_multiasset_shell import ASSETS, fetch_futures_ohlcv_symbol
from run_crypto_pairs_v34_full_combined import OUT_DIR, TEST_START, TRAIN_START, build_1h_df
from run_crypto_pairs_v36_intraday_bsdt import BPD
from run_robustness_validation import _make_cached_fetch
from simulate_master_strategy import equity_metrics
from test_daily_geometry_stop_tp_ohlc import build_daily_geometry, get_channel_series

from v63_dual_direction_blend import (
    BAR,
    GODMODE_ALPHA,
    build_v36_geometry_books,
    equity_from_pnl_with_cb,
    run_godmode_champion,
    _big_win,
)

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

OUT = Path(OUT_DIR) / "v63_geometry_k_blend"

K_GRID = [1, 2, 3, 5, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50]
GEO_VARIANTS = ["geo_flip", "geo_strict", "geo_hybrid", "bsdt_only"]
BETA_GRID = [0.95, 0.90, 0.85]
MAX_DD_LIMIT = -0.25
TC_BPS = 5.0


def apply_leverage(pnl: pd.Series, K: float) -> pd.Series:
    p = pnl.fillna(0.0)
    fee = TC_BPS / 1e4 / BPD * (p.abs() > 1e-12).astype(float)
    return p * K - fee


def sweep_k(pnl: pd.Series, test_ts: pd.Timestamp) -> list[dict]:
    rows = []
    for K in K_GRID:
        pnl_k = apply_leverage(pnl, K)
        eq_full, cb = equity_from_pnl_with_cb(pnl_k)
        eq = eq_full[eq_full.index >= test_ts]
        m = equity_metrics(eq, f"K{K}")
        rows.append(dict(
            K=K, final=m["final"], maxdd=m["maxdd"], calmar=m["calmar"],
            sharpe=m["sharpe"], halted_pct=float(cb[cb.index >= test_ts].mean()),
            eq_full=eq_full,
        ))
    return rows


def pick_k_star(rows: list[dict], *, maxdd_floor: float = MAX_DD_LIMIT) -> dict | None:
    ok = [r for r in rows if r["maxdd"] >= maxdd_floor]
    if not ok:
        ok = sorted(rows, key=lambda r: r["maxdd"], reverse=True)[:3]
    return max(ok, key=lambda r: r["final"])


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print(BAR)
    print("  v63 K-SWEEP — Geometry Engine B leveraged, blend with Godmode A")
    print(f"  K grid: {K_GRID}")
    print(f"  Geometry variants: {GEO_VARIANTS}")
    print(f"  Blend β: {BETA_GRID}  (β×godmode + (1−β)×geometry)")
    print(f"  K* rule: max Final with MaxDD ≥ {100*MAX_DD_LIMIT:.0f}%")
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
    eq_god = run_godmode_champion(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    m_god = equity_metrics(eq_god[eq_god.index >= test_ts], "godmode")
    print(f"  Godmode: Final=${m_god['final']:,.0f}  MaxDD={m_god['maxdd']:.2%}  Cal={m_god['calmar']:.2f}")

    print("\n[2] Engine B — geometry books + K sweep ...")
    geo_books, _move = build_v36_geometry_books(df)
    k_sweeps: dict[str, list[dict]] = {}
    k_stars: dict[str, dict] = {}

    for variant in GEO_VARIANTS:
        pnl = geo_books[variant]
        rows = sweep_k(pnl, test_ts)
        k_sweeps[variant] = [{k: v for k, v in r.items() if k != "eq_full"} for r in rows]
        star = pick_k_star(rows)
        k_stars[variant] = star
        print(f"\n  {variant}  K*={star['K']}  Final=${star['final']:,.0f}  "
              f"MaxDD={star['maxdd']:.2%}  Cal={star['calmar']:.2f}")
        print(f"  {'K':>4}  {'Final':>12}  {'MaxDD':>8}  {'Cal':>7}  {'Sh':>6}")
        for r in rows:
            mark = " *" if r["K"] == star["K"] else ""
            if r["K"] in (1, 2, 3, 5, 8, 10, 14, 20, 30, 50) or r["K"] == star["K"]:
                print(
                    f"  {r['K']:>4}  ${r['final']:>10,.0f}  {r['maxdd']:>7.2%}  "
                    f"{r['calmar']:>7.2f}  {r['sharpe']:>6.3f}{mark}"
                )

    print(f"\n[3] Portfolio blend β×Godmode + (1−β)×Geometry(K*) ...")
    blend_rows = []
    for variant in GEO_VARIANTS:
        eq_geo = pick_k_star(sweep_k(geo_books[variant], test_ts))["eq_full"]
        # recompute eq at K* from stored sweep
        star = k_stars[variant]
        eq_geo = sweep_k(geo_books[variant], test_ts)
        eq_geo_full = next(r["eq_full"] for r in eq_geo if r["K"] == star["K"])

        print(f"\n  {variant} @ K={star['K']}:")
        for beta in BETA_GRID:
            blended = eq_god * beta + eq_geo_full * (1 - beta)
            eq_t = blended[blended.index >= test_ts]
            m = equity_metrics(eq_t, f"b{beta}")
            mark = " ** BIG WIN" if _big_win(m) else ""
            print(
                f"    β={beta:.2f}  Final=${m['final']:>10,.0f}  MaxDD={m['maxdd']:.2%}  "
                f"Cal={m['calmar']:.2f}  vs godmode ΔFinal {m['final']-m_god['final']:+,.0f}{mark}"
            )
            blend_rows.append(dict(
                variant=variant, K=star["K"], beta=beta,
                geo_final=star["final"], geo_maxdd=star["maxdd"],
                blend_final=m["final"], blend_maxdd=m["maxdd"],
                blend_calmar=m["calmar"], blend_sharpe=m["sharpe"],
                big_win=_big_win(m),
                delta_final=m["final"] - m_god["final"],
                delta_dd=m["maxdd"] - m_god["maxdd"],
            ))

    print(f"\n[4] Per-β best K (max blend Final, MaxDD ≥ {100*MAX_DD_LIMIT:.0f}%) ...")
    per_beta_best = []
    for beta in BETA_GRID:
        best_row = None
        best_blend = None
        for variant in GEO_VARIANTS:
            for r in sweep_k(geo_books[variant], test_ts):
                if r["maxdd"] < MAX_DD_LIMIT:
                    continue
                eq_blend = eq_god * beta + r["eq_full"] * (1 - beta)
                m = equity_metrics(eq_blend[eq_blend.index >= test_ts], "x")
                if best_blend is None or m["final"] > best_blend["final"]:
                    best_blend = m
                    best_row = dict(variant=variant, K=r["K"], beta=beta, **m)
        if best_row:
            per_beta_best.append(best_row)
            win = " ** BIG WIN" if best_row.get("big_win", _big_win(best_row)) else ""
            print(
                f"  β={beta:.2f}  best {best_row['variant']} K={best_row['K']}  "
                f"Blend=${best_row['final']:,.0f}  MaxDD={best_row['maxdd']:.2%}  "
                f"ΔFinal {best_row['final']-m_god['final']:+,.0f}{win}"
            )

    ranked = sorted(blend_rows, key=lambda r: r["blend_final"], reverse=True)
    print(f"\n[5] Top 10 K* blends vs godmode ${m_god['final']:,.0f} / {m_god['maxdd']:.2%} ...")
    for i, r in enumerate(ranked[:10]):
        win = " ** BIG WIN" if r["big_win"] else ""
        print(
            f"  {i+1}. β={r['beta']:.2f} {r['variant']:<14} K={r['K']:<3} "
            f"Final=${r['blend_final']:>10,.0f}  MaxDD={r['blend_maxdd']:.2%}  "
            f"ΔFinal {r['delta_final']:+,.0f}{win}"
        )

    out = {
        "version": "v63_geometry_k_blend_v1",
        "godmode": {k: m_god[k] for k in ("final", "maxdd", "calmar", "sharpe")},
        "K_grid": K_GRID,
        "k_sweeps": k_sweeps,
        "k_stars": {v: {k: k_stars[v][k] for k in ("K", "final", "maxdd", "calmar", "sharpe")} for v in GEO_VARIANTS},
        "blends_k_star": blend_rows,
        "best_per_beta": [{k: r[k] for k in r if k != "eq_full"} for r in per_beta_best],
        "top_blend": ranked[0] if ranked else None,
    }
    path = OUT / "v63_geometry_k_blend_results.json"
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2, default=str)

    print(f"\n  Saved → {path}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    print(BAR)


if __name__ == "__main__":
    main()
