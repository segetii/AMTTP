# -*- coding: utf-8 -*-
"""
v69_geo_paper_hourly.py — PAPER for the shipped v69 book
========================================================

NOT the LowDD×K16 ODE proxy.

  80%  geo_flip_K16  = v34 1h book → BSDT_comb_agc → direction_flip → K=16
  20%  V55_Final     = ODE lottery (K=6.5), research CB only
  overlay            = post-moon ×0.5 for 90d after a +50% month
  CB                 = 8% halt / 4% resume / 90d rolling peak
                       NO G2.4 rebase (that tweak caused the dump)

geo_flip is flat unless BSDT is in a position. Timer stays OFF until verified.
"""
from __future__ import annotations

import csv
import io
import json
import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent
CONFIG_F = ROOT / "v69_geo_paper_config.json"
STATE_F = ROOT / "v69_geo_paper_state.json"
LOG_F = ROOT / "v69_geo_paper_log.csv"
STATUS_F = ROOT / "v69_geo_paper_status.json"

BAR = "=" * 80
EPS = 1e-12
BPD = 24
N_AGENTS, N_FEATURES = 8, 8
CALIB_BARS = 500
TRAIN_START = pd.Timestamp("2021-01-01")
TEST_START = pd.Timestamp("2023-01-01")
Z_RSS_NORMAL, Z_RSS_ELEVATED, Z_RSS_PRECOLLAPSE = 0.5, 1.5, 2.5
AGC_SPAN_ATTACK, AGC_SPAN_DECAY = 2160, 168
A_FIRE_THRESH = 0.65

LOG_COLS = [
    "datetime_utc", "btc_close", "eth_close", "sol_close",
    "geo_in_pos", "geo_fired", "geo_dir", "geo_halted", "final_halted",
    "pnl_geo", "ret_geo_pct", "ret_final_pct", "ret_blend_pct",
    "equity_geo", "equity_final", "equity_blend",
    "dd_blend_pct", "overlay_k", "note",
]


def load_config() -> dict:
    with open(CONFIG_F) as f:
        return json.load(f)


def write_status(payload: dict) -> None:
    with open(STATUS_F, "w") as f:
        json.dump(payload, f, indent=2, default=str)


def append_log(row: dict) -> None:
    is_new = not LOG_F.exists()
    with open(LOG_F, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if is_new:
            w.writeheader()
        w.writerow(row)


# ── Binance 1h (same venue as the v34 book) ────────────────────────────────

def fetch_klines(symbol: str, start: str, end: str) -> pd.Series:
    start_ms = int(pd.Timestamp(start).timestamp() * 1000)
    end_ms = int(pd.Timestamp(end).timestamp() * 1000)
    recs, cursor = [], start_ms
    url = "https://fapi.binance.com/fapi/v1/klines"
    while cursor < end_ms:
        r = requests.get(url, params={
            "symbol": symbol, "interval": "1h",
            "startTime": cursor, "endTime": end_ms, "limit": 1500,
        }, timeout=30)
        r.raise_for_status()
        batch = r.json()
        if not batch:
            break
        recs.extend(batch)
        nxt = int(batch[-1][0]) + 3_600_000
        if nxt <= cursor:
            break
        cursor = nxt
        if len(batch) < 1500:
            break
    if not recs:
        return pd.Series(dtype=float, name=symbol)
    ts = pd.to_datetime([int(x[0]) for x in recs], unit="ms")
    px = np.array([float(x[4]) for x in recs])
    s = pd.Series(px, index=ts, name=symbol).sort_index()
    return s[~s.index.duplicated(keep="last")]


def build_1h_df(start: str, end: str) -> pd.DataFrame:
    prices = {}
    for sym, col in [("ETHUSDT", "eth"), ("BTCUSDT", "btc"), ("SOLUSDT", "sol")]:
        print(f"  {sym} ...", flush=True)
        prices[col] = fetch_klines(sym, start, end)
    df = pd.DataFrame({"eth": prices["eth"], "btc": prices["btc"], "sol": prices["sol"]}).dropna()
    for a in ("eth", "btc", "sol"):
        df[f"ret_{a}"] = np.log(df[a] / df[a].shift(1))
        df[f"log_{a}"] = np.log(df[a])
    df["btc_dom"] = df["ret_btc"] - df["ret_eth"]
    df["spread_ret_eb"] = df["ret_eth"] - df["ret_btc"]
    return df.dropna()


# ── v34 1h book (verbatim) ─────────────────────────────────────────────────

def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))


def compute_1h_strategies(df: pd.DataFrame) -> dict:
    n3, n7 = 3 * BPD, 7 * BPD
    mH1 = df["ret_eth"].rolling(n3, min_periods=BPD).sum()
    mH2 = df["ret_btc"].rolling(n3, min_periods=BPD).sum()
    mH3 = df["spread_ret_eb"].rolling(n3, min_periods=BPD).sum()
    mH4 = df["btc_dom"].rolling(n7, min_periods=2 * BPD).mean()
    mH5 = df["ret_sol"].rolling(n3, min_periods=BPD).sum()
    pos_m = np.sign(mH4.shift(1))
    return {
        "H1_trend_eth": (np.sign(mH1.shift(1)) * df["ret_eth"]).fillna(0.0),
        "H2_trend_btc": (np.sign(mH2.shift(1)) * df["ret_btc"]).fillna(0.0),
        "H3_pairs_trd": (np.sign(mH3.shift(1)) * df["spread_ret_eb"]).fillna(0.0),
        "H4_macro": ((pos_m * df["ret_btc"] + (-pos_m) * df["ret_eth"]) / 2.0).fillna(0.0),
        "H5_trend_sol": (np.sign(mH5.shift(1)) * df["ret_sol"]).fillna(0.0),
    }


def compute_quality(strats: dict) -> pd.DataFrame:
    vol_w, sh_w = 60 * BPD, 120 * BPD
    t_vol = 0.01 / np.sqrt(float(BPD))
    ann = 252.0 * BPD
    out = {}
    for k, p in strats.items():
        rv = p.rolling(vol_w, min_periods=BPD * 5).std().clip(lower=1e-9)
        rm = p.rolling(sh_w, min_periods=BPD * 10).mean()
        rs = p.rolling(sh_w, min_periods=BPD * 10).std().clip(lower=1e-9)
        q = _sigmoid((rm / rs * np.sqrt(ann)).fillna(0.0) * 2.0)
        out[k] = (q * (t_vol / rv).clip(upper=5.0)).shift(1).fillna(0.0)
    return pd.DataFrame(out)


def assemble_combined(all_pnls: dict, Q: pd.DataFrame) -> pd.Series:
    eff = pd.DataFrame({k: Q[k] for k in all_pnls if k in Q.columns}, index=Q.index)
    row_sum = eff.sum(axis=1).replace(0.0, np.nan)
    eff = eff.div(row_sum, axis=0).fillna(0.0)
    pnl = pd.Series(0.0, index=Q.index)
    for k, p in all_pnls.items():
        pnl = pnl + eff.get(k, 0.0) * p.reindex(Q.index, fill_value=0.0)
    return pnl


# ── v36 panel + BSDT_comb_agc + direction_flip (published formulas) ────────

def build_state_panel(df: pd.DataFrame) -> np.ndarray:
    T = len(df)
    X = np.zeros((T, N_AGENTS, N_FEATURES))
    r_btc, r_eth, r_sol = df["ret_btc"].fillna(0).values, df["ret_eth"].fillna(0).values, df["ret_sol"].fillna(0).values
    r_bnb = r_eth * 0.70
    p_btc, p_eth, p_sol = np.cumprod(1 + r_btc), np.cumprod(1 + r_eth), np.cumprod(1 + r_sol)
    r_eb = np.concatenate([[0.0], np.diff(np.log(p_eth / p_btc))])
    r_es = np.concatenate([[0.0], np.diff(np.log(p_eth / p_sol))])
    btc_dom = df["btc_dom"].fillna(0.45).values
    usdt_dom = np.clip(1.0 - btc_dom - 0.18, 0.04, 0.50)
    r_btcdom = np.concatenate([[0.0], np.diff(btc_dom)])
    r_usd = np.concatenate([[0.0], np.diff(usdt_dom)])
    rets = [r_btc, r_eth, r_sol, r_bnb, r_eb, r_usd, r_btcdom, r_es]
    for i, ret in enumerate(rets):
        X[:, i, 0] = ret
        X[:, i, 1] = pd.Series(ret).rolling(4, min_periods=1).sum().shift(1).fillna(0).values
        vol_p = np.abs(ret)
        v_mu = pd.Series(vol_p).rolling(24, min_periods=4).mean().fillna(0).values
        v_std = pd.Series(vol_p).rolling(24, min_periods=4).std().fillna(1e-9).values + 1e-9
        X[:, i, 2] = np.clip((vol_p - v_mu) / v_std, -5, 5)
        rvol = pd.Series(ret).rolling(20, min_periods=4).std().fillna(0).values
        X[:, i, 3] = rvol
        mom = pd.Series(ret).rolling(72, min_periods=BPD).sum().shift(1).fillna(0).values
        X[:, i, 4] = np.sign(mom)
        X[:, i, 6] = np.concatenate([[0.0], np.diff(np.abs(ret))])
        X[:, i, 7] = np.clip(np.abs(ret) / np.maximum(rvol, 1e-9), 0, 10)
    return np.nan_to_num(X, nan=0.0, posinf=5.0, neginf=-5.0)


def mahalanobis_energy(X: np.ndarray, calib_mask: np.ndarray) -> np.ndarray:
    flat = X.reshape(len(X), -1)
    C = flat[calib_mask]
    mu = C.mean(axis=0)
    cov = np.cov(C, rowvar=False) + 1e-6 * np.eye(flat.shape[1])
    try:
        inv = np.linalg.pinv(cov)
    except np.linalg.LinAlgError:
        inv = np.eye(flat.shape[1])
    d = flat - mu
    return np.einsum("ij,jk,ik->i", d, inv, d)


def build_bsdt_signals(e_t: np.ndarray, calib_mask: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    cal = e_t[calib_mask]
    theta = max(float(np.percentile(cal, 90)) if len(cal) else 121.0, 1.0)
    rss_mu = float(np.mean(cal / (cal + theta))) if len(cal) else 0.5
    rss_sig = max(float(np.std(cal / (cal + theta))) if len(cal) else 0.1, 1e-6)
    gam = e_t / (e_t + theta)
    size_mult = np.clip(1.0 - gam, 0.0, 1.0)
    RSS = gam
    z_fixed = (RSS - rss_mu) / rss_sig
    a_att, a_dec = 2.0 / (AGC_SPAN_ATTACK + 1), 2.0 / (AGC_SPAN_DECAY + 1)
    agc = np.empty(len(RSS))
    agc[0] = rss_mu
    for i in range(1, len(RSS)):
        a = a_att if RSS[i] > agc[i - 1] else a_dec
        agc[i] = (1.0 - a) * agc[i - 1] + a * RSS[i]
    z_agc = (RSS - agc) / rss_sig

    def zones(z):
        return np.where(z >= Z_RSS_PRECOLLAPSE, 0.0,
               np.where(z >= Z_RSS_ELEVATED, size_mult * 0.5,
               np.where(z >= Z_RSS_NORMAL, size_mult, 1.0)))

    entry_ok = (z_agc < Z_RSS_ELEVATED).astype(float)
    exit_now = (z_agc >= Z_RSS_PRECOLLAPSE).astype(float)
    # fired gate from activity (published A_FIRE on lagged z of |ret| energy)
    act = pd.Series(np.abs(df["ret_btc"].fillna(0).values), index=df.index)
    zA = ((act - act.where(calib_mask).mean()) / (act.where(calib_mask).std() + 1e-9)).fillna(0)
    fired = (zA.shift(1).fillna(0) > A_FIRE_THRESH).astype(float)
    # maj_coh: majority of lagged 24h signs agreeing with B1 (prev BTC sign)
    mom = np.sign(df[["ret_btc", "ret_eth", "ret_sol", "spread_ret_eb"]].rolling(24).sum().shift(1).fillna(0))
    vsum = mom.sum(axis=1).values
    majority = np.sign(vsum) * (np.abs(vsum) >= 2).astype(float)
    B1 = np.sign(df["ret_btc"].shift(1).fillna(0).values)
    maj_coh = np.where(np.sign(majority) == np.sign(B1), majority, 0.0)
    return pd.DataFrame({
        "size_mult": size_mult,
        "rss_size": zones(z_fixed),
        "rss_size_agc": zones(z_agc),
        "entry_ok": entry_ok,
        "exit_now": exit_now,
        "exit_now_agc": exit_now,
        "R_t": 1.0,
        "tau_lin": 9999.0,
        "RSS_t": RSS,
        "gate_fired": fired.values,
        "dir_majcoh": maj_coh,
        "e_t": e_t,
    }, index=df.index)


def apply_bsdt_comb_agc(base: pd.Series, sig: pd.DataFrame) -> pd.Series:
    s = sig.reindex(base.index, method="ffill").fillna(0.0)
    rs = s["rss_size_agc"].shift(1).fillna(1.0)
    eo = s["entry_ok"].shift(1).fillna(0.0)
    en = s["exit_now_agc"].shift(1).fillna(0.0)
    active = np.zeros(len(base))
    in_pos = False
    for t in range(len(base)):
        if not in_pos and eo.iloc[t] > 0:
            in_pos = True
        if in_pos and en.iloc[t] > 0:
            in_pos = False
        active[t] = 1.0 if in_pos else 0.0
    return base.fillna(0.0) * rs * active


def direction_flip(base: pd.Series, sig: pd.DataFrame) -> pd.Series:
    """Published apply_direction_to_pnl(..., mode='direction_flip')."""
    d = sig.reindex(base.index, method="ffill").fillna(0)
    b = base.fillna(0).values
    d_sig = d["dir_majcoh"].shift(1).fillna(0)
    gate = d["gate_fired"].shift(1).fillna(0)
    flip = np.where(gate > 0, np.where(d_sig != 0, np.sign(d_sig.values), np.sign(b)), np.sign(b))
    return pd.Series(np.abs(b) * flip, index=base.index, name="geo_flip")


def apply_leverage(pnl: pd.Series, K: float, tc_bps: float) -> pd.Series:
    p = pnl.fillna(0.0)
    fee = tc_bps / 1e4 / BPD * (p.abs() > 1e-12).astype(float)
    return p * K - fee


def build_geo_flip_pnl(df: pd.DataFrame, cfg: dict) -> tuple[pd.Series, pd.DataFrame]:
    print("  v34 1h book ...")
    strats = compute_1h_strategies(df)
    v34 = assemble_combined(strats, compute_quality(strats))
    print("  v36 panel + BSDT_comb_agc + direction_flip ...")
    X = build_state_panel(df)
    train = (df.index >= TRAIN_START) & (df.index < TEST_START)
    calib = np.zeros(len(df), dtype=bool)
    idx = np.where(train)[0]
    if len(idx) >= CALIB_BARS:
        calib[idx[-CALIB_BARS:]] = True
    else:
        calib[: min(CALIB_BARS, len(df))] = True
    e_t = mahalanobis_energy(X, calib)
    sig = build_bsdt_signals(e_t, calib, df)
    bsdt = apply_bsdt_comb_agc(v34, sig)
    geo = direction_flip(bsdt, sig)
    levered = apply_leverage(geo, cfg["K_GEO"], cfg["TC_BPS"])
    in_pos = (bsdt.abs() > 1e-12).mean()
    print(f"  BSDT in-position {100 * in_pos:.1f}% of bars  (should be sparse)")
    return levered, sig


# ── Research CB: 8/4/90 rolling peak, no rebase, no G2.4 ───────────────────

def update_roll_peak(eng: dict, window: int, eq: float) -> float:
    bar_i = int(eng.get("bar_i", 0))
    hist = [[int(t), float(v)] for t, v in eng.get("peak_hist", [])]
    hist = [p for p in hist if p[0] > bar_i - window]
    while hist and hist[-1][1] <= eq:
        hist.pop()
    hist.append([bar_i, float(eq)])
    eng["peak_hist"] = hist
    eng["bar_i"] = bar_i + 1
    eng["peak_window"] = float(hist[0][1])
    return eng["peak_window"]


def step_cb_research(eng: dict, cfg: dict) -> tuple[bool, str]:
    window = int(cfg["CB_WINDOW_DAYS"]) * 24
    eq = float(eng["equity"])
    peak = update_roll_peak(eng, window, eq)
    dd = max(0.0, 1.0 - eq / max(peak, EPS))
    eng["cb_dd"] = dd
    event = ""
    if not eng["halted"]:
        if dd >= cfg["CB_HALT"]:
            eng["halted"] = True
            event = f"CB_FIRED (DD={dd:.1%})"
    elif dd <= cfg["CB_RESUME"]:
        eng["halted"] = False
        event = f"CB_RESUMED (std, DD={dd:.1%})"
    return eng["halted"], event


# ── V55_Final ODE (lottery sleeve only) ────────────────────────────────────

def regularise_g7(Sigma, kappa_max):
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, float(vals[-1]) / kappa_max)
    S = (vecs * vals) @ vecs.T
    return 0.5 * (S + S.T)


def ode_step(buf, y, kappa_max, na):
    std_v = np.where(buf.std(axis=0) < EPS, EPS, buf.std(axis=0))
    B = buf / std_v[None, :]
    mu = B.mean(axis=0)
    Sigma = np.cov(B.T) + EPS * np.eye(na)
    if kappa_max is not None:
        Sigma = regularise_g7(Sigma, kappa_max)
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, EPS)
    Si = (vecs * (1.0 / vals)) @ vecs.T
    F = Si @ (mu - y)
    rhs = float(np.linalg.norm(F))
    gamma = float(np.linalg.norm(y)) * rhs
    y_new = mu + vecs @ (np.exp(-1.0 / vals) * (vecs.T @ (y - mu)))
    w_raw = (Si @ mu) / std_v
    w_abs = np.sum(np.abs(w_raw))
    w = w_raw / w_abs if w_abs > EPS else np.ones(na) / na
    return y_new, rhs, gamma, w


# ── State ──────────────────────────────────────────────────────────────────

def empty_sleeve(init: float) -> dict:
    return dict(
        equity=init, peak_alltime=init, peak_window=init,
        peak_hist=[[0, init]], bar_i=0, halted=False, cb_dd=0.0,
        y=None, price_history={},
    )


def load_state() -> dict | None:
    if not STATE_F.exists():
        return None
    with open(STATE_F) as f:
        s = json.load(f)
    if s.get("engine_final", {}).get("y") is not None:
        s["engine_final"]["y"] = np.array(s["engine_final"]["y"])
    return s


def save_state(state: dict) -> None:
    out = json.loads(json.dumps(state, default=str))
    if state.get("engine_final", {}).get("y") is not None:
        out["engine_final"]["y"] = np.asarray(state["engine_final"]["y"]).tolist()
    with open(STATE_F, "w") as f:
        json.dump(out, f, indent=2, default=str)


def step_overlay(state, cfg, bar_ts, raw_ret):
    ov = cfg["overlay"]
    if not ov.get("enabled"):
        state["overlay_equity"] *= (1.0 + raw_ret)
        return raw_ret, 1.0
    ym = [bar_ts.year, bar_ts.month]
    if state.get("overlay_cur_ym") is None:
        state["overlay_cur_ym"] = ym
        state["overlay_month_start"] = state["overlay_equity"]
    elif state["overlay_cur_ym"] != ym:
        mret = state["overlay_equity"] / max(state["overlay_month_start"], EPS) - 1.0
        if mret >= ov["gain_thresh_monthly"]:
            state["overlay_derisk_left"] = int(ov["cooldown_days"]) * 24
        state["overlay_month_start"] = state["overlay_equity"]
        state["overlay_cur_ym"] = ym
    k = ov["derisk_k"] if int(state.get("overlay_derisk_left", 0)) > 0 else 1.0
    adj = raw_ret * k
    state["overlay_equity"] *= (1.0 + adj)
    state["overlay_peak"] = max(state.get("overlay_peak", state["overlay_equity"]), state["overlay_equity"])
    if int(state.get("overlay_derisk_left", 0)) > 0:
        state["overlay_derisk_left"] -= 1
    return adj, k


def main() -> None:
    print(BAR)
    print("  v69 PAPER — real geo_flip_K16 80% + V55_Final 20%")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}  MODE=paper  TIMER=off")
    print(BAR)
    cfg = load_config()
    if cfg.get("mode") != "paper":
        raise SystemExit("refusing: mode is not paper")

    end = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    print("\n[1] Binance 1h futures ...")
    df = build_1h_df("2021-01-01", end)
    df.index = pd.DatetimeIndex(df.index).tz_localize(None)
    print(f"  bars={len(df)}  last={df.index[-1]}")

    print("\n[2] geo_flip book ...")
    geo_pnl, sig = build_geo_flip_pnl(df, cfg)

    close = pd.DataFrame({
        "BTC-USD": df["btc"], "ETH-USD": df["eth"], "SOL-USD": df["sol"],
    })
    close.index = pd.DatetimeIndex(close.index)

    state = load_state()
    if state is None:
        print("\n[3] First run — paper book starts at INIT, no warmup PnL.")
        init = float(cfg["INIT"])
        a = float(cfg["alpha"])
        state = dict(
            engine_geo=empty_sleeve(init * (1 - a)),
            engine_final=empty_sleeve(init * a),
            overlay_equity=init,
            overlay_peak=init,
            overlay_derisk_left=0,
            overlay_month_start=init,
            overlay_cur_ym=None,
            last_ts=str(close.index[-1]),
            last_prices={c: float(close[c].iloc[-1]) for c in close.columns},
            total_bars=0,
        )
        # warm Final ODE on history (signals only, equity stays at slice)
        R = np.diff(np.log(np.maximum(close.values, EPS)), axis=0)
        y = np.zeros(3)
        buf = deque(maxlen=cfg["COV_WINDOW_BARS"])
        for row in R:
            buf.append(row)
            if len(buf) >= 10:
                y, _, _, _ = ode_step(np.array(buf), y, None, 3)
        state["engine_final"]["y"] = y
        tail = min(cfg["COV_WINDOW_BARS"] + 1, len(close))
        state["engine_final"]["price_history"] = {
            c: close[c].iloc[-tail:].tolist() for c in close.columns
        }
        save_state(state)
        write_status(dict(
            mode="paper", status="warmed_up", engine="geo_flip_K16+V55_Final",
            last_bar=state["last_ts"],
            equity_overlay=init, equity_geo=state["engine_geo"]["equity"],
            equity_final=state["engine_final"]["equity"],
            halted_geo=False, halted_final=False,
            note="First run. Timer stays OFF. Next run compounds new bars only.",
        ))
        print(f"  Start equity $1,000  (geo $800 / final $200)")
        print(BAR)
        return

    last = pd.Timestamp(state["last_ts"]).tz_localize(None)
    new_idx = close.index[close.index > last]
    if len(new_idx) == 0:
        write_status(dict(
            mode="paper", status="idle_no_new_bars", engine="geo_flip_K16+V55_Final",
            last_bar=state["last_ts"],
            equity_overlay=state["overlay_equity"],
            equity_geo=state["engine_geo"]["equity"],
            equity_final=state["engine_final"]["equity"],
            halted_geo=state["engine_geo"]["halted"],
            halted_final=state["engine_final"]["halted"],
        ))
        print("  No new bars.")
        print(BAR)
        return

    print(f"\n[3] Compounding {len(new_idx)} new bar(s) ...")
    prev_px = state["last_prices"]
    for ts in new_idx:
        prices = {c: float(close.loc[ts, c]) for c in close.columns}
        # geo sleeve
        halt_g, ev_g = step_cb_research(state["engine_geo"], cfg)
        raw_g = 0.0 if halt_g else float(geo_pnl.reindex([ts]).fillna(0.0).iloc[0])
        if halt_g:
            raw_g = 0.0
        state["engine_geo"]["equity"] *= (1.0 + raw_g)
        state["engine_geo"]["peak_alltime"] = max(
            state["engine_geo"]["peak_alltime"], state["engine_geo"]["equity"]
        )

        # Final ODE
        r_today = np.array([
            np.log(prices[c] / max(float(prev_px[c]), EPS)) for c in close.columns
        ])
        fe = state["engine_final"]
        ph = fe["price_history"]
        for c in close.columns:
            ph[c].append(prices[c])
            if len(ph[c]) > cfg["COV_WINDOW_BARS"] + 1:
                ph[c].pop(0)
        rows = []
        n = len(ph[close.columns[0]])
        for t in range(1, n):
            rows.append([np.log(ph[c][t] / max(ph[c][t - 1], EPS)) for c in close.columns])
        B = np.array(rows) if rows else np.zeros((1, 3))
        y = np.array(fe["y"])
        if len(B) >= 10:
            y, rhs, gamma, w = ode_step(B, y, None, 3)
        else:
            y, rhs, gamma, w = y, 0.0, 0.0, np.ones(3) / 3
        fe["y"] = y
        halt_f, ev_f = step_cb_research(fe, cfg)
        k_mult = 1.0
        if not halt_f:
            k_mult /= (1.0 + 0.5 * max(gamma * rhs, 0.0))
        unit = float(w @ r_today) - cfg["RT_BPS"] / 1e4
        ret_f = 0.0 if halt_f else max(cfg["K_FINAL"] * k_mult * unit, -0.95)
        fe["equity"] *= (1.0 + ret_f)
        fe["peak_alltime"] = max(fe["peak_alltime"], fe["equity"])

        prev_book = state["engine_geo"]["equity"] / (1.0 + raw_g) + fe["equity"] / (1.0 + ret_f)
        book = state["engine_geo"]["equity"] + fe["equity"]
        raw_blend = book / max(prev_book, EPS) - 1.0
        adj, ov_k = step_overlay(state, cfg, ts, raw_blend)
        note = " | ".join(filter(None, [ev_g, ev_f]))
        fired = float(sig.reindex([ts])["gate_fired"].fillna(0).iloc[0]) if ts in sig.index else 0.0
        gdir = float(sig.reindex([ts])["dir_majcoh"].fillna(0).iloc[0]) if ts in sig.index else 0.0
        in_pos = int(abs(raw_g) > 1e-12)
        append_log(dict(
            datetime_utc=ts.strftime("%Y-%m-%d %H:%M"),
            btc_close=round(prices["BTC-USD"], 2),
            eth_close=round(prices["ETH-USD"], 2),
            sol_close=round(prices["SOL-USD"], 2),
            geo_in_pos=in_pos, geo_fired=int(fired > 0), geo_dir=round(gdir, 2),
            geo_halted=int(halt_g), final_halted=int(halt_f),
            pnl_geo=round(raw_g, 6),
            ret_geo_pct=round(raw_g * 100, 4),
            ret_final_pct=round(ret_f * 100, 4),
            ret_blend_pct=round(adj * 100, 4),
            equity_geo=round(state["engine_geo"]["equity"], 2),
            equity_final=round(fe["equity"], 2),
            equity_blend=round(state["overlay_equity"], 2),
            dd_blend_pct=round(100 * max(0, 1 - state["overlay_equity"] / max(state["overlay_peak"], EPS)), 2),
            overlay_k=ov_k, note=note,
        ))
        tag = " [GEO HALT]" if halt_g else (" [in]" if in_pos else " [flat]")
        print(f"  {ts}  ret={adj*100:+.3f}%  eq=${state['overlay_equity']:,.0f}{tag}")
        prev_px = prices
        state["total_bars"] = state.get("total_bars", 0) + 1

    state["last_ts"] = str(new_idx[-1])
    state["last_prices"] = {c: float(close.loc[new_idx[-1], c]) for c in close.columns}
    save_state(state)
    write_status(dict(
        mode="paper", status="ok", engine="geo_flip_K16+V55_Final",
        last_bar=state["last_ts"], bars_processed=len(new_idx),
        equity_overlay=round(state["overlay_equity"], 2),
        equity_geo=round(state["engine_geo"]["equity"], 2),
        equity_final=round(state["engine_final"]["equity"], 2),
        dd_overlay=round(max(0, 1 - state["overlay_equity"] / max(state["overlay_peak"], EPS)), 4),
        halted_geo=state["engine_geo"]["halted"],
        halted_final=state["engine_final"]["halted"],
        cb_dd_geo=round(state["engine_geo"].get("cb_dd", 0), 4),
        cb_dd_final=round(state["engine_final"].get("cb_dd", 0), 4),
        timer="off",
    ))
    print(f"\n  Overlay ${state['overlay_equity']:,.2f}")
    print(BAR)


if __name__ == "__main__":
    main()
