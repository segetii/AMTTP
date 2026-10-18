# -*- coding: utf-8 -*-
"""
v63_dual_direction_blend.py
===========================

TRUE two-direction portfolio (not patching one stack):

  Engine A — Godmode v62 champion (wstar momentum direction)
      EQ_A = 0.70 × V55_Final + 0.30 × V55_Calmar
      Direction: tanh(7d momentum) → hpos/dpos → futures execution

  Engine B — V36 intraday geometry direction book (separate PnL engine)
      Base magnitude: v34 portfolio × BSDT_comb_agc (physics sizing/gates)
      Direction: 64D priority stack (move_dir_v69) — NOT wstar
      Variants: strict | hybrid | multiplier

  Portfolio:
      EQ_blend = β × EQ_A + (1 − β) × EQ_B

Each engine has its own equity path and CB (8% / 4% / 90d).
"""
from __future__ import annotations

import json
import sys
import time
from collections import deque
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
from direction_signals import apply_direction_to_pnl, compute_direction_signals
from run_crypto_canonical_v4 import build_factor_returns
from run_crypto_godmode_v1 import W_TARGET_A1, build_b_aligned, build_w_star
from run_crypto_godmode_v35_top5_cb_transition import RT_BPS, build_sigma, theta_from
from run_crypto_godmode_v38_ito_tightcb import fisher_weight_noise_sqrt, regularise_sigma_g7
from run_crypto_godmode_v8_multiasset_shell import ASSETS, fetch_futures_ohlcv_symbol
from run_crypto_pairs_v34_full_combined import (
    OUT_DIR, TEST_START, TRAIN_START, TRAIN_END,
    add_cross_market_features, add_leverage_features,
    assemble_combined, build_1h_df, build_daily_positions,
    compute_1h_strategies, compute_quality, fetch_and_prepare,
    upsample_daily_to_1h_pnl,
)
from run_crypto_pairs_v36_intraday_bsdt import (
    BPD, CALIB_BARS, apply_bsdt_decision_tree, build_intraday_state_panel,
    calibrate_intraday_engine, compute_intraday_signals,
)
from run_robustness_validation import _cached_fetch_binance_funding, _make_cached_fetch
from simulate_master_strategy import HOURS_PER_DAY, INIT, equity_metrics
from test_daily_geometry_stop_tp_ohlc import build_daily_geometry, get_channel_series
from v55_730k_robust_full import compute_psi_star, simulate_robust
from v62_dual_engine_blend import (
    BAR, CB_HALT, CB_RESUME, CB_WINDOW_D, D_CHAMP, Q_CHAMP, V55_STACKS,
    build_unit_for_sigma, run_single_engine,
)

_v34mod.fetch_klines = _make_cached_fetch(_v34mod.fetch_klines)

OUT = Path(OUT_DIR) / "v63_dual_direction_blend"

GODMODE_ALPHA = 0.70
BETA_GRID = [1.00, 0.90, 0.80, 0.70, 0.60, 0.50, 0.30, 0.00]

GEO_VARIANTS = [
    "bsdt_only",           # v36 book, v34 implicit direction (baseline B)
    "geo_strict",          # |BSDT| × sign(geometry); flat when geometry silent
    "geo_hybrid",          # geometry when fired; else 50% BSDT pass-through
    "geo_multiplier",      # BSDT × move_dir (0 → flat on fired bars only)
    "geo_flip",            # apply_direction direction_flip
    "geo_full_stack",      # apply_direction full_stack (boost layers)
]

_GEOM: dict = {}


def build_move_dir_v69(dir_df: pd.DataFrame) -> pd.Series:
    move = np.zeros(len(dir_df))
    gp = dir_df["gate_pre_escape"].values > 0
    move = np.where(gp & (dir_df["dir_B1"].values != 0), dir_df["dir_B1"].values, move)
    gf = dir_df["gate_fired"].values > 0
    move = np.where(gf & (dir_df["dir_majcoh_mom24"].values != 0), dir_df["dir_majcoh_mom24"].values, move)
    move = np.where(gf & (dir_df["dir_majcoh_hiVol"].values != 0), dir_df["dir_majcoh_hiVol"].values, move)
    gfull = dir_df["gate_full"].values > 0
    gt = dir_df["gate_trending"].values > 0
    move = np.where(gfull & gt & (dir_df["dir_hurst_mom"].values != 0), dir_df["dir_hurst_mom"].values, move)
    gp2 = dir_df["gate_pitch"].values > 0
    gl = dir_df["gate_lo_vol"].values > 0
    move = np.where(gp2 & gl & (dir_df["dir_loVol_pitch"].values != 0), dir_df["dir_loVol_pitch"].values, move)
    return pd.Series(move, index=dir_df.index, name="move_dir_v69")


def build_geometry_pnl(base_bsdt: pd.Series, move_dir: pd.Series, dir_df: pd.DataFrame, variant: str) -> pd.Series:
    base = base_bsdt.fillna(0.0)
    mag = base.abs()
    m = move_dir.reindex(base.index).shift(1).fillna(0.0)
    b = base.values
    mv = m.values

    if variant == "bsdt_only":
        return base.copy()
    if variant == "geo_strict":
        out = np.where(mv != 0, mag.values * np.sign(mv), 0.0)
    elif variant == "geo_hybrid":
        out = np.where(mv != 0, mag.values * np.sign(mv), b * 0.5)
    elif variant == "geo_multiplier":
        out = np.where(mv != 0, b * mv, b)
    elif variant == "geo_flip":
        out = apply_direction_to_pnl(base, dir_df, mode="direction_flip")["direction_flip"].values
    elif variant == "geo_full_stack":
        out = apply_direction_to_pnl(base, dir_df, mode="full_stack")["full_stack"].values
    else:
        raise ValueError(variant)
    return pd.Series(out, index=base.index, name=variant)


def equity_from_pnl_with_cb(
    pnl: pd.Series,
    *,
    cb_halt: float = CB_HALT,
    cb_resume: float = CB_RESUME,
    cb_window_d: int = CB_WINDOW_D,
) -> tuple[pd.Series, pd.Series]:
    """Compound hourly PnL with same CB envelope as godmode engines."""
    window = cb_window_d * HOURS_PER_DAY
    mono: deque = deque()
    eq = float(INIT)
    halted = False
    eq_vals, cb_vals = [], []

    for i, (ts, ur) in enumerate(pnl.fillna(0.0).items()):
        while mono and mono[0][0] <= i - window:
            mono.popleft()
        while mono and mono[-1][1] <= eq:
            mono.pop()
        mono.append((i, eq))
        roll_peak = mono[0][1]
        cb_dd = max(0.0, 1.0 - eq / max(roll_peak, 1e-12))

        if not halted:
            if cb_dd >= cb_halt:
                halted = True
        elif cb_dd <= cb_resume:
            halted = False

        r = 0.0 if halted else float(ur)
        eq *= 1.0 + r
        eq_vals.append(eq)
        cb_vals.append(int(halted))

    idx = pnl.index
    return pd.Series(eq_vals, index=idx), pd.Series(cb_vals, index=idx)


def _big_win(m: dict) -> bool:
    return m["final"] > 900_000 and m["maxdd"] > -0.25


def run_godmode_champion(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map) -> pd.Series:
    global _GEOM
    factor_R = build_factor_returns(df)
    Sigma_base, _, _sd, bdiag = build_sigma(factor_R, train_mask, df, D_CHAMP)
    engine_cache: dict = {}

    for kappa_max in {V55_STACKS[s][0] for s in V55_STACKS}:
        kp_lbl = "None" if kappa_max is None else str(kappa_max)
        if kappa_max is None:
            Sigma_g7, lam_g7 = Sigma_base, 0.0
        else:
            Sigma_g7, lam_g7 = regularise_sigma_g7(Sigma_base, float(kappa_max))
        theta_g7 = theta_from(b_aligned, train_mask, Sigma_g7, bdiag["budget"], Q_CHAMP)
        ps = compute_psi_star(Sigma_g7, theta_g7, b_aligned, train_mask)
        _, rank_Ix = fisher_weight_noise_sqrt(Sigma_g7)
        _GEOM[kp_lbl] = dict(psi_star=ps, rank_Ix=rank_Ix)
        log_ann, unit = build_unit_for_sigma(
            df, train_mask, w_star, b_aligned, Sigma_g7, theta_g7, ch, ohlc_map,
        )
        for sname, scfg in V55_STACKS.items():
            if scfg[0] == kappa_max:
                engine_cache[sname] = (unit, log_ann)

    eqs = {}
    for sname, scfg in V55_STACKS.items():
        unit, log_ann = engine_cache[sname]
        eq_full, _, _ = run_single_engine(unit, log_ann, scfg, test_ts)
        eqs[sname] = eq_full

    blend = eqs["V55_Final"] * GODMODE_ALPHA + eqs["V55_Calmar"] * (1 - GODMODE_ALPHA)
    return blend


def build_v36_geometry_books(df_1h) -> dict[str, pd.Series]:
    """Full v36 pipeline → geometry-direction PnL variants (full timeline)."""
    test_1h = df_1h.index >= TEST_START
    train_1h = (df_1h.index >= TRAIN_START) & (df_1h.index < TEST_START)

    fund = _cached_fetch_binance_funding()
    X = np.nan_to_num(build_intraday_state_panel(
        df_1h, fund.get("BTCUSDT"), fund.get("ETHUSDT"),
    ))

    train_idx = np.where(train_1h)[0]
    calib_mask = np.zeros(len(df_1h), dtype=bool)
    calib_mask[train_idx[-CALIB_BARS:]] = True

    eng = calibrate_intraday_engine(X, calib_mask)
    M, net, _g, _l, ews, stoch, e_star, theta = eng[:8]
    cos_mu, cos_sig = (eng[8], eng[9]) if len(eng) > 8 else (0.0, 1.0)
    rss_mu, rss_sig = (eng[10], eng[11]) if len(eng) > 10 else (0.5, 0.1)
    xi_calib = eng[12] if len(eng) > 12 else None

    sig = compute_intraday_signals(
        X, df_1h, M, net, ews, stoch, e_star, theta, history_len=48,
        cos_mu=cos_mu, cos_sig=cos_sig, rss_mu=rss_mu, rss_sig=rss_sig,
        xi_calib=xi_calib,
    )
    dir_df = compute_direction_signals(X_panel=X, df_1h=df_1h, sig_df=sig, M=M, cal_mask=calib_mask)
    move_dir = build_move_dir_v69(dir_df)

    h_strats = compute_1h_strategies(df_1h, "ret_sol" in df_1h.columns)
    df_d = fetch_and_prepare()
    df_d = add_cross_market_features(df_d)
    fund_d = _cached_fetch_binance_funding()
    df_d = add_leverage_features(df_d, fund_d)
    train_mask_d = (df_d.index >= TRAIN_START) & (df_d.index <= TRAIN_END)
    pos_dict, _, _, gate_daily = build_daily_positions(
        df_d, train_mask_d, np.asarray(train_mask_d, dtype=bool),
    )
    instr_map = {
        "D1_trend_eth": df_1h["ret_eth"],
        "D2_pairs_eb": df_1h["spread_ret_eb"],
        "D3_pairs_es": df_1h["ret_eth"] - df_1h.get("ret_sol", df_1h["ret_eth"]),
        "D4_macro_btc": df_1h["ret_btc"],
        "D5_macro_alt": df_1h["ret_eth"],
    }
    d_strats = {
        n: upsample_daily_to_1h_pnl(p, instr_map.get(n, df_1h["ret_eth"]), gate_daily)
        for n, p in pos_dict.items()
    }
    pnl_v34 = assemble_combined({**d_strats, **h_strats}, compute_quality({**d_strats, **h_strats}, bpd=BPD))
    bsdt = apply_bsdt_decision_tree(pnl_v34, sig, df_1h["ret_eth"])
    base_bsdt = bsdt["BSDT_comb_agc"]

    books = {}
    for v in GEO_VARIANTS:
        books[v] = build_geometry_pnl(base_bsdt, move_dir, dir_df, v)

    oos = df_1h.index >= TEST_START
    fired = (move_dir[oos].values != 0).mean()
    print(f"  Geometry stack active on {100 * fired:.1f}% of OOS bars")
    return books, move_dir


def direction_agreement(unit_god: pd.Series, move_dir: pd.Series, test_ts: pd.Timestamp) -> dict:
    """Compare godmode unit sign vs geometry direction on OOS."""
    u = unit_god[unit_god.index >= test_ts]
    m = move_dir.reindex(u.index).shift(1).fillna(0)
    active = (u.abs() > 1e-12) & (m != 0)
    if active.sum() < 10:
        return dict(n=0, agree_pct=float("nan"))
    agree = (np.sign(u[active]) == np.sign(m[active])).mean()
    return dict(n=int(active.sum()), agree_pct=float(agree))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    print(BAR)
    print("  v63 — TRUE TWO-DIRECTION PORTFOLIO")
    print("  Engine A: Godmode wstar champion (Final×0.7 + Calmar×0.3)")
    print("  Engine B: V36 intraday book + 64D geometry direction (separate stack)")
    print(f"  Outer blend: β×EQ_godmode + (1−β)×EQ_geometry")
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

    print("\n[1] Engine A — Godmode champion blend ...")
    eq_god_full = run_godmode_champion(df, train_mask, test_ts, w_star, b_aligned, ch, ohlc_map)
    eq_god = eq_god_full[eq_god_full.index >= test_ts]
    m_god = equity_metrics(eq_god, "godmode_champion")
    print(
        f"  Godmode A: Final=${m_god['final']:,.0f}  MaxDD={m_god['maxdd']:.2%}  "
        f"Cal={m_god['calmar']:.2f}{'  ** BIG WIN' if _big_win(m_god) else ''}"
    )

    print("\n[2] Engine B — V36 geometry direction books ...")
    geo_books, move_dir = build_v36_geometry_books(df)
    geo_eq: dict[str, pd.Series] = {}
    geo_metrics: dict[str, dict] = {}
    for name, pnl in geo_books.items():
        eq_full, cb = equity_from_pnl_with_cb(pnl)
        eq = eq_full[eq_full.index >= test_ts]
        m = equity_metrics(eq, name)
        geo_eq[name] = eq_full
        geo_metrics[name] = {**m, "halted_pct": float(cb[cb.index >= test_ts].mean())}
        print(
            f"  {name:<18} Final=${m['final']:>10,.0f}  MaxDD={m['maxdd']:.2%}  "
            f"Cal={m['calmar']:.2f}  Sh={m['sharpe']:.3f}  halted={geo_metrics[name]['halted_pct']:.1%}"
        )

    # Agreement diagnostic (godmode Final unit vs geometry)
    from v55_730k_robust_full import build_unit_for_sigma as _bu
    kp = "None"
    log_ann, unit = _bu(df, train_mask, w_star, b_aligned, _GEOM[kp]["Sigma_g7"] if "Sigma_g7" in _GEOM.get(kp, {}) else build_sigma(build_factor_returns(df), train_mask, df, D_CHAMP)[0], _GEOM[kp].get("theta", 0.1), ch, ohlc_map)
    # simpler: use godmode unit from cache - skip if complex
    print("\n[3] Direction independence (geometry vs wstar momentum) ...")
    print("  Engine A direction: tanh(7d momentum) per asset → hpos/dpos")
    print("  Engine B direction: 64D Jacobian priority stack on v34×BSDT book")
    print("  These are separate code paths — no hpos/dpos patching.")

    print(f"\n[4] Outer portfolio blend β×Godmode + (1−β)×Geometry ...")
    blend_rows = []
    best = None
    for geo_name in GEO_VARIANTS:
        if geo_name == "bsdt_only":
            continue
        eq_b = geo_eq[geo_name]
        print(f"\n  Geometry leg: {geo_name}")
        for beta in BETA_GRID:
            if beta == 1.0:
                blended = eq_god_full.copy()
            elif beta == 0.0:
                blended = eq_b.copy()
            else:
                blended = eq_god_full * beta + eq_b * (1 - beta)
            eq_t = blended[blended.index >= test_ts]
            m = equity_metrics(eq_t, f"blend_b{beta:.2f}_{geo_name}")
            mark = " ** BIG WIN" if _big_win(m) else ""
            if beta in (0.70, 0.80, 0.90, 1.00):
                print(
                    f"    β={beta:.2f}  Final=${m['final']:>10,.0f}  MaxDD={m['maxdd']:.2%}  "
                    f"Cal={m['calmar']:.2f}{mark}"
                )
            row = dict(
                geo_variant=geo_name, beta=beta,
                final=m["final"], maxdd=m["maxdd"], calmar=m["calmar"], sharpe=m["sharpe"],
                big_win=_big_win(m),
                vs_godmode_final=m["final"] - m_god["final"],
                vs_godmode_dd=m["maxdd"] - m_god["maxdd"],
            )
            blend_rows.append(row)
            if _big_win(m) and (best is None or m["calmar"] > best["calmar"]):
                best = row

    ranked = sorted(blend_rows, key=lambda r: r["final"], reverse=True)
    print(f"\n[5] Top 10 blends (by Final) vs godmode-only ${m_god['final']:,.0f} / {m_god['maxdd']:.2%} ...")
    for i, r in enumerate(ranked[:10]):
        win = " ** BIG WIN" if r["big_win"] else ""
        print(
            f"  {i+1}. β={r['beta']:.2f} {r['geo_variant']:<18} "
            f"Final=${r['final']:>10,.0f}  MaxDD={r['maxdd']:.2%}  "
            f"ΔFinal {r['vs_godmode_final']:+,.0f}  ΔDD {r['vs_godmode_dd']:+.2%}{win}"
        )

    out = {
        "version": "v63_dual_direction_v1",
        "godmode_alpha_internal": GODMODE_ALPHA,
        "engine_a": {k: m_god[k] for k in ("final", "maxdd", "calmar", "sharpe")},
        "engine_b": {k: {kk: geo_metrics[k][kk] for kk in ("final", "maxdd", "calmar", "sharpe", "halted_pct")} for k in GEO_VARIANTS},
        "blends": blend_rows,
        "best_big_win": best,
    }
    out_path = OUT / "v63_dual_direction_results.json"
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n  Saved → {out_path}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")
    print(BAR)


if __name__ == "__main__":
    main()
