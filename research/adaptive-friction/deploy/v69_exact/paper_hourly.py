# -*- coding: utf-8 -*-
"""
paper_hourly.py — paper account on the EXACT v69 stack from D:\\results

  80% geo_flip_K16  = build_v36_geometry_books + build_pnl_engine_equity
  20% V55_Final     = build_godmode_engine_equities
  overlay           = apply_post_moonshot_overlay

All builders are the D:\\results files copied into this folder.
Timer stays off until you enable it.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd


def _install_pandas_compat() -> None:
    """Keep the research calls working on pandas 3 without changing the books."""
    nd = pd.core.generic.NDFrame
    if getattr(nd.fillna, "_v69_compat", False):
        return
    orig_fillna = nd.fillna

    def fillna(self, value=None, *args, method=None, **kwargs):
        if method == "ffill":
            return self.ffill(limit=kwargs.get("limit"))
        if method == "bfill":
            return self.bfill(limit=kwargs.get("limit"))
        if method is not None:
            raise TypeError(f"unsupported fillna method {method}")
        return orig_fillna(self, value, *args, **kwargs)

    fillna._v69_compat = True
    nd.fillna = fillna

    for cls in (pd.Series, pd.DataFrame):
        orig_reindex = cls.reindex

        def reindex(self, *args, method=None, _orig=orig_reindex, **kwargs):
            out = _orig(self, *args, **kwargs)
            if method == "ffill":
                return out.ffill()
            if method == "bfill":
                return out.bfill()
            if method is not None:
                raise TypeError(f"unsupported reindex method {method}")
            return out

        cls.reindex = reindex


_install_pandas_compat()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_crypto_godmode_v27_all_microstructure as v27
import run_crypto_pairs_v34_full_combined as _v34mod
from run_crypto_godmode_v1 import W_TARGET_A1, build_b_aligned, build_w_star
from run_crypto_godmode_v35_top5_cb_transition import RT_BPS
from run_crypto_godmode_v8_multiasset_shell import ASSETS, fetch_futures_ohlcv_symbol
from run_crypto_pairs_v34_full_combined import TEST_START, TRAIN_START, build_1h_df
from run_robustness_validation import _make_cached_fetch
from test_daily_geometry_stop_tp_ohlc import build_daily_geometry, get_channel_series
from v63_dual_direction_blend import build_v36_geometry_books
from v63_engine_b_geometry import GEO_FLIP_K, build_pnl_engine_equity
from v64_shared import apply_post_moonshot_overlay
from v64_way_forward import build_godmode_engine_equities
from v69_deploy_runner import load_config, tier_weights

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

STATE_F = HERE / "paper_state.json"
STATUS_F = HERE / "paper_status.json"
LOG_F = HERE / "paper_log.csv"
BAR = "=" * 80


def write_status(d: dict) -> None:
    STATUS_F.write_text(json.dumps(d, indent=2, default=str), encoding="utf-8")


def load_state() -> dict | None:
    if not STATE_F.exists():
        return None
    return json.loads(STATE_F.read_text(encoding="utf-8"))


def save_state(s: dict) -> None:
    STATE_F.write_text(json.dumps(s, indent=2, default=str), encoding="utf-8")


def build_exact_equities(end: str):
    cfg = load_config()
    test_ts = pd.Timestamp(TEST_START)
    print("  [1] 1h book ...")
    for sym in ["BTCUSDT", "ETHUSDT", "SOLUSDT"]:
        v27._get_ms(sym)
    df, _ = build_1h_df(start="2021-01-01", end=end)
    train_mask = (df.index >= TRAIN_START) & (df.index < TEST_START)
    w_star = build_w_star(df, W_TARGET=W_TARGET_A1)
    b_aligned = build_b_aligned(w_star)
    v27.RT_COST = RT_BPS / 10_000.0
    ohlc_map = {
        s: fetch_futures_ohlcv_symbol(s, start="2021-01-01", end=end)
        for _, s, _, _ in ASSETS
    }
    build_daily_geometry()
    ch = get_channel_series()

    print("  [2] V55_Final godmode ...")
    eq_god = build_godmode_engine_equities(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    print("  [3] geo_flip_K16 v36 book ...")
    geo_books, _ = build_v36_geometry_books(df)
    eq_geo = build_pnl_engine_equity(geo_books, "geo_flip", GEO_FLIP_K)
    w = tier_weights(cfg)
    return df, eq_god["V55_Final"], eq_geo, w, cfg


def main() -> None:
    print(BAR)
    print("  v69 EXACT paper — D:\\results builders, this folder only")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  timer=hourly")
    print(BAR)

    # Exclusive end at the current hour so only closed 1h bars are booked.
    end = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0).strftime("%Y-%m-%d %H:%M:%S")
    df, eq_final, eq_geo, w, cfg = build_exact_equities(end)
    # align
    idx = eq_final.index.union(eq_geo.index).sort_values()
    eq_final = eq_final.reindex(idx).ffill()
    eq_geo = eq_geo.reindex(idx).ffill()
    last_ts = str(idx[-1])

    state = load_state()
    init = float(cfg.get("init_capital_usd", 1000.0))
    a_final = float(w.get("V55_Final", 0.2))
    a_geo = float(w.get("geo_flip_K16", 0.8))

    if state is None:
        state = dict(
            last_ts=last_ts,
            equity_final=init * a_final,
            equity_geo=init * a_geo,
            overlay_equity=init,
            overlay_peak=init,
            bars=0,
        )
        save_state(state)
        write_status(dict(
            mode="paper",
            engine="EXACT v69 from D:\\results",
            status="warmed_up",
            last_bar=last_ts,
            equity_overlay=init,
            equity_geo=state["equity_geo"],
            equity_final=state["equity_final"],
            weights=w,
            note="Exact builders ran. Paper starts at $1000. Timer hourly.",
        ))
        print(f"\n  Warmed. last_bar={last_ts}  paper=$1,000")
        print(BAR)
        return

    last = pd.Timestamp(state["last_ts"])
    new = idx[idx > last]
    if len(new) == 0:
        write_status(dict(
            mode="paper", engine="EXACT v69 from D:\\results", status="idle_no_new_bars",
            last_bar=state["last_ts"], equity_overlay=state["overlay_equity"],
            equity_geo=state["equity_geo"], equity_final=state["equity_final"],
            weights=w,
        ))
        print("  No new bars.")
        print(BAR)
        return

    ov = cfg.get("overlay", {})
    rows = []
    for ts in new:
        prev = idx[idx.get_loc(ts) - 1]
        r_f = float(eq_final.loc[ts] / max(float(eq_final.loc[prev]), 1e-12) - 1.0)
        r_g = float(eq_geo.loc[ts] / max(float(eq_geo.loc[prev]), 1e-12) - 1.0)
        state["equity_final"] *= (1.0 + r_f)
        state["equity_geo"] *= (1.0 + r_g)
        raw = a_final * r_f + a_geo * r_g
        # overlay applied on the blended paper path via the same function on a 2-point series
        book_prev = state["overlay_equity"]
        tmp = pd.Series([book_prev, book_prev * (1.0 + raw)], index=[prev, ts])
        if ov.get("enabled", True):
            tmp = apply_post_moonshot_overlay(
                tmp,
                gain_thresh=float(ov.get("gain_thresh_monthly", 0.5)),
                derisk_k=float(ov.get("derisk_k", 0.5)),
                cooldown_days=int(ov.get("cooldown_days", 90)),
            )
        state["overlay_equity"] = float(tmp.iloc[-1])
        state["overlay_peak"] = max(state.get("overlay_peak", state["overlay_equity"]), state["overlay_equity"])
        state["bars"] = state.get("bars", 0) + 1
        rows.append(f"{ts},{r_g:.6f},{r_f:.6f},{state['overlay_equity']:.2f}")
        print(f"  {ts}  geo={r_g*100:+.3f}%  final={r_f*100:+.3f}%  eq=${state['overlay_equity']:,.0f}")

    state["last_ts"] = str(new[-1])
    save_state(state)
    if rows:
        new_file = not LOG_F.exists()
        with open(LOG_F, "a", encoding="utf-8") as f:
            if new_file:
                f.write("datetime,ret_geo,ret_final,equity_overlay\n")
            f.write("\n".join(rows) + "\n")
    write_status(dict(
        mode="paper", engine="EXACT v69 from D:\\results", status="ok",
        last_bar=state["last_ts"], bars_processed=len(new),
        equity_overlay=round(state["overlay_equity"], 2),
        equity_geo=round(state["equity_geo"], 2),
        equity_final=round(state["equity_final"], 2),
        weights=w, timer="hourly",
    ))
    print(f"\n  Overlay ${state['overlay_equity']:,.2f}")
    print(BAR)


if __name__ == "__main__":
    main()
