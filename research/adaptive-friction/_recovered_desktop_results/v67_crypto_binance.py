# -*- coding: utf-8 -*-
"""
v67_crypto_binance.py  —  CGS/CEK-v4 Crypto Live Paper Trading via Binance Testnet
====================================================================================

Extends v66 dual-engine dry test to ACTUALLY PLACE FUTURES ORDERS on Binance Testnet.

Run EVERY HOUR (catches up on all missed bars automatically).

Flow each run
─────────────
  1. Load state + fetch hourly prices (yfinance)
  2. Run CGS dual-engine ODE step + CB check  (same as v66)
  3. Fetch current Binance futures positions + USDT balance
  4. Compute target positions from blended CGS weights
  5. Place market orders to rebalance (BTCUSDT, ETHUSDT, SOLUSDT perp futures)
  6. Log everything + send email alerts

Setup (one-time)
────────────────
  1. Go to https://testnet.binancefuture.com
  2. Register / login -> click "Get 10,000 USDT" (free testnet balance)
  3. Go to API Management -> Create Key -> copy to config
  4. Run this script — it places real testnet futures orders

Scheduling
──────────
  Windows Task Scheduler:
    Program : C:\\...\\python.exe
    Args    : C:\\...\\v67_crypto_binance.py
    Trigger : Daily, repeat every 1 hour
"""
from __future__ import annotations

import csv
import io
import json
import math
import smtplib
import sys
from collections import deque
from datetime import datetime, timedelta, timezone
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
from binance.client import Client
from binance.exceptions import BinanceAPIException

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT     = Path(__file__).parent
CONFIG_F = ROOT / "v67_crypto_binance_config.json"
STATE_F  = ROOT / "v67_crypto_binance_state.json"
LOG_F    = ROOT / "v67_crypto_binance_log.csv"

BAR = "=" * 80
EPS = 1e-12

LOG_COLS = [
    "datetime_utc",
    "btc_close", "eth_close", "sol_close",
    "blend_w_BTC", "blend_w_ETH", "blend_w_SOL",
    "target_BTC_usdt", "target_ETH_usdt", "target_SOL_usdt",
    "rhs_A", "rhs_B",
    "eng_A_halted", "eng_B_halted",
    "ret_blend_pct", "paper_equity",
    "binance_usdt_balance",
    "orders_placed", "note",
]


# ════════════════════════════════════════════════════════════════════════════════
# CONFIG + EMAIL
# ════════════════════════════════════════════════════════════════════════════════

def load_config() -> dict:
    if not CONFIG_F.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_F}")
    with open(CONFIG_F) as f:
        return json.load(f)


def send_email(cfg: dict, subject: str, body: str) -> bool:
    ec = cfg["email"]
    if not ec.get("enabled", False):
        return False
    if ec.get("sender_email", "").startswith("YOUR_"):
        print("  [EMAIL] Skipped — credentials not configured.")
        return False
    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = f"[CGS Crypto] {subject}"
        msg["From"]    = ec["sender_email"]
        msg["To"]      = ec["recipient_email"]
        msg.attach(MIMEText(body, "plain"))
        with smtplib.SMTP(ec["smtp_server"], ec["smtp_port"], timeout=15) as s:
            s.starttls()
            s.login(ec["sender_email"], ec["sender_password"])
            s.sendmail(ec["sender_email"], ec["recipient_email"], msg.as_string())
        print(f"  [EMAIL] Sent: {subject}")
        return True
    except Exception as e:
        print(f"  [EMAIL] Failed: {e}")
        return False


# ════════════════════════════════════════════════════════════════════════════════
# CGS ODE  (same as v66)
# ════════════════════════════════════════════════════════════════════════════════

def regularise_g7(Sigma: np.ndarray, kappa_max: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(Sigma)
    vals = np.maximum(vals, vals[-1] / kappa_max)
    S = (vecs * vals) @ vecs.T
    return 0.5 * (S + S.T)


def ode_step(buf: np.ndarray, y: np.ndarray, kappa_max, na: int):
    buf = buf[np.isfinite(buf).all(axis=1)]
    if len(buf) < max(10, na + 2):
        return y, 0.0, 0.0, np.ones(na) / na
    std_v = buf.std(axis=0)
    std_v = np.where(std_v < EPS, EPS, std_v)
    B     = buf / std_v[None, :]
    mu    = B.mean(axis=0)
    Sigma = np.cov(B.T) + EPS * np.eye(na)
    if kappa_max is not None:
        Sigma = regularise_g7(Sigma, kappa_max)
    try:
        vals, vecs = np.linalg.eigh(Sigma)
    except np.linalg.LinAlgError:
        vals, vecs = np.linalg.eigh(Sigma + 1e-4 * np.eye(na))
    vals   = np.maximum(vals, EPS)
    inv_v  = 1.0 / vals
    Si     = (vecs * inv_v) @ vecs.T
    F        = Si @ (mu - y)
    rhs_norm = float(np.linalg.norm(F))
    gamma    = float(np.linalg.norm(y)) * rhs_norm
    decay = np.exp(-inv_v)
    y_new = mu + vecs @ (decay * (vecs.T @ (y - mu)))
    w_raw = (Si @ mu) / std_v
    w_abs = np.sum(np.abs(w_raw))
    w_t   = w_raw / w_abs if w_abs > EPS else np.ones(na) / na
    return y_new, rhs_norm, gamma, w_t


def build_return_buffer(ph: dict, assets: list[str]) -> np.ndarray:
    na   = len(assets)
    rows = []
    n    = len(ph[assets[0]])
    for t in range(1, n):
        ps = [ph[a][t] for a in assets]
        pp = [ph[a][t - 1] for a in assets]
        if any(p <= 0 or q <= 0 for p, q in zip(ps, pp)):
            continue
        row = np.array([np.log(p / q) for p, q in zip(ps, pp)])
        if np.isfinite(row).all():
            rows.append(row)
    return np.array(rows) if rows else np.zeros((1, na))


# ════════════════════════════════════════════════════════════════════════════════
# CB LOGIC  (same as v66, per-engine)
# ════════════════════════════════════════════════════════════════════════════════

def check_cb(eng: dict, cfg_e: dict, cb_halt: float, cb_resume: float,
             rhs_norm: float, na: int) -> tuple[bool, str]:
    c_sigma  = cfg_e["g24_eta"] * na
    g24_lock = cfg_e["g24_lock"]
    rel_thr  = cfg_e["release_thr"]
    rel_ext  = cfg_e["release_ext"]

    eq     = eng["equity"]
    peak_w = eng["peak_window"]
    halted = eng["halted"]
    bh     = eng["bars_halted"]
    cb_dd  = max(0.0, 1.0 - eq / max(peak_w, EPS))
    event  = ""

    if not halted:
        if cb_dd >= cb_halt:
            eng["halted"]      = True
            eng["bars_halted"] = 0
            eng["rhs_extra"]   = 0
            eng["cb_events"]   = eng.get("cb_events", 0) + 1
            event = f"CB_FIRED (DD={cb_dd:.1%})"
    else:
        eng["bars_halted"] += 1
        bh = eng["bars_halted"]
        rhs_extra = eng.get("rhs_extra", 0)
        if rhs_extra > 0:
            eng["rhs_extra"] -= 1
        else:
            std_r = cb_dd <= cb_resume
            g24_r = bh >= g24_lock and cb_dd <= cb_resume + c_sigma * bh
            if std_r or g24_r:
                if rel_thr > 0.0 and rhs_norm >= rel_thr:
                    eng["rhs_extra"] = rel_ext
                else:
                    eng["halted"]      = False
                    eng["bars_halted"] = 0
                    eng["rhs_extra"]   = 0
                    reason = "G2.4" if g24_r and not std_r else "std"
                    event  = f"CB_RESUMED ({reason}, {bh}bars)"

    return eng["halted"], event


# ════════════════════════════════════════════════════════════════════════════════
# STATE
# ════════════════════════════════════════════════════════════════════════════════

def _empty_eng(init_eq: float) -> dict:
    return dict(y=None, equity=init_eq, peak_alltime=init_eq, peak_window=init_eq,
                halted=False, bars_halted=0, rhs_extra=0, cb_events=0, price_history={})


def load_state() -> dict | None:
    if not STATE_F.exists():
        return None
    with open(STATE_F) as f:
        s = json.load(f)
    for k in ("engine_A", "engine_B"):
        s[k]["y"] = np.array(s[k]["y"])
    return s


def save_state(state: dict) -> None:
    out = json.loads(json.dumps(state, default=str))
    for k in ("engine_A", "engine_B"):
        out[k]["y"] = state[k]["y"].tolist()
    with open(STATE_F, "w") as f:
        json.dump(out, f, indent=2, default=str)


def init_state(cfg: dict, close: pd.DataFrame) -> dict:
    sc         = cfg["strategy"]
    assets     = sc["assets"]
    na         = len(assets)
    cov_window = sc["COV_WINDOW_BARS"]
    init_eq    = sc["INIT"]

    R  = np.diff(np.log(np.maximum(close[assets].values, EPS)), axis=0)
    yA = np.zeros(na); yB = np.zeros(na)
    buf: deque = deque(maxlen=cov_window)
    kA = sc["engines"]["V55_Final"]["kappa_max"]
    kB = sc["engines"]["V55_LowDD"]["kappa_max"]
    for r in R:
        buf.append(r)
        if len(buf) >= max(10, na + 2):
            yA, _, _, _ = ode_step(np.array(buf), yA, kA, na)
            yB, _, _, _ = ode_step(np.array(buf), yB, kB, na)

    tail = min(cov_window + 1, len(close))
    engA = _empty_eng(init_eq)
    engB = _empty_eng(init_eq)
    for eng in (engA, engB):
        eng["price_history"] = {a: close[a].iloc[-tail:].tolist() for a in assets}
    engA["y"] = yA; engB["y"] = yB

    return dict(engine_A=engA, engine_B=engB,
                last_ts=str(close.index[-1]),
                last_prices={a: float(close[a].iloc[-1]) for a in assets},
                total_bars=len(R))


# ════════════════════════════════════════════════════════════════════════════════
# BINANCE FUTURES
# ════════════════════════════════════════════════════════════════════════════════

# Precision map — minimum qty step for each symbol
_SYMBOL_PRECISION = {
    "BTCUSDT": {"qty_step": 0.001, "min_notional": 5.0},
    "ETHUSDT": {"qty_step": 0.001, "min_notional": 5.0},
    "SOLUSDT": {"qty_step": 0.1,   "min_notional": 5.0},
}


def connect_binance(cfg: dict) -> Client | None:
    bc = cfg["binance"]
    if bc["api_key"].startswith("YOUR_"):
        print("  [BINANCE] API keys not configured — running signal-only mode.")
        return None
    client = Client(
        api_key    = bc["api_key"],
        api_secret = bc["api_secret"],
        testnet    = bc.get("testnet", True),
    )
    if bc.get("testnet", True):
        client.FUTURES_URL = "https://testnet.binancefuture.com/fapi"
    return client


def get_futures_balance(client: Client) -> float:
    """Returns available USDT balance in futures wallet."""
    try:
        balances = client.futures_account_balance()
        for b in balances:
            if b["asset"] == "USDT":
                return float(b["balance"])
    except Exception as e:
        print(f"  [BINANCE] Balance fetch failed: {e}")
    return 0.0


def get_futures_positions(client: Client, symbols: list[str]) -> dict[str, float]:
    """Returns {symbol: position_amt} (negative = short)."""
    try:
        pos_info = client.futures_position_information()
        pos_map  = {p["symbol"]: float(p["positionAmt"]) for p in pos_info}
        return {s: pos_map.get(s, 0.0) for s in symbols}
    except Exception as e:
        print(f"  [BINANCE] Position fetch failed: {e}")
        return {s: 0.0 for s in symbols}


def set_leverage(client: Client, symbols: list[str], leverage: int) -> None:
    for sym in symbols:
        try:
            client.futures_change_leverage(symbol=sym, leverage=leverage)
        except BinanceAPIException:
            pass  # Already set or not needed


def round_qty(qty: float, step: float) -> float:
    """Round quantity down to nearest step size."""
    if step <= 0:
        return qty
    decimals = max(0, -int(math.floor(math.log10(step))))
    return round(math.floor(qty / step) * step, decimals)


def place_futures_orders(
    client:    Client,
    symbols:   list[str],
    targets:   dict[str, float],   # {symbol: target_qty (negative=short)}
    positions: dict[str, float],   # {symbol: current_qty}
    min_usdt:  float,
    prices:    dict[str, float],   # {symbol: price}
) -> list[str]:
    """Rebalance futures positions to targets."""
    orders = []
    for sym in symbols:
        delta = targets[sym] - positions[sym]
        prec  = _SYMBOL_PRECISION.get(sym, {"qty_step": 0.001, "min_notional": 5.0})
        step  = prec["qty_step"]
        delta_r = round_qty(abs(delta), step)

        if delta_r * prices.get(sym, 1.0) < max(min_usdt, prec["min_notional"]):
            continue

        side = "BUY" if delta > 0 else "SELL"
        try:
            order = client.futures_create_order(
                symbol   = sym,
                side     = side,
                type     = "MARKET",
                quantity = delta_r,
            )
            desc = f"{side} {delta_r} {sym}  (${delta_r * prices.get(sym,0):.0f})"
            orders.append(desc)
            print(f"  [ORDER] {desc}  id={order['orderId']}")
        except BinanceAPIException as e:
            print(f"  [ORDER] {sym} failed: {e}")
    return orders


def close_all_futures(client: Client, symbols: list[str],
                       positions: dict[str, float]) -> list[str]:
    """Close all open futures positions (CB halt)."""
    closed = []
    for sym in symbols:
        qty = positions.get(sym, 0.0)
        if abs(qty) < 1e-6:
            continue
        side = "SELL" if qty > 0 else "BUY"
        prec = _SYMBOL_PRECISION.get(sym, {"qty_step": 0.001, "min_notional": 5.0})
        qty_r = round_qty(abs(qty), prec["qty_step"])
        try:
            client.futures_create_order(
                symbol        = sym,
                side          = side,
                type          = "MARKET",
                quantity      = qty_r,
                reduceOnly    = True,
            )
            closed.append(f"CLOSED {sym}")
            print(f"  [ORDER] Closed {sym} qty={qty_r}")
        except BinanceAPIException as e:
            print(f"  [ORDER] Close {sym} failed: {e}")
    return closed


# ════════════════════════════════════════════════════════════════════════════════
# LOG
# ════════════════════════════════════════════════════════════════════════════════

def append_log(row: dict) -> None:
    is_new = not LOG_F.exists()
    with open(LOG_F, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print(BAR)
    print("  CGS / CEK-v4  CRYPTO LIVE PAPER TRADING  —  Binance Futures Testnet")
    print(f"  Run at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(BAR)

    cfg     = load_config()
    sc      = cfg["strategy"]
    assets  = sc["assets"]
    syms    = sc["futures_symbols"]   # BTCUSDT, ETHUSDT, SOLUSDT
    na      = len(assets)
    alpha   = sc["alpha"]
    ecfg_A  = sc["engines"]["V55_Final"]
    ecfg_B  = sc["engines"]["V55_LowDD"]

    # ── Connect Binance ────────────────────────────────────────────────────────
    print("\n[1] Connecting to Binance Futures Testnet ...")
    binance = connect_binance(cfg)
    bn_balance = 0.0
    if binance:
        set_leverage(binance, syms, sc.get("leverage", 6))
        bn_balance = get_futures_balance(binance)
        mode = "TESTNET" if cfg["binance"].get("testnet", True) else "*** LIVE ***"
        print(f"  USDT balance : ${bn_balance:,.2f}  [{mode}]")
    else:
        print("  Running in SIGNAL-ONLY mode.")

    # ── Fetch prices ──────────────────────────────────────────────────────────
    print("\n[2] Fetching hourly OHLCV ...")
    start_dt = (datetime.now(timezone.utc) - timedelta(days=728)).strftime("%Y-%m-%d")
    raw = yf.download(assets, start=start_dt, interval="1h",
                      auto_adjust=True, progress=False, threads=True)
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"][assets].dropna(how="all").ffill().bfill()
    else:
        close = raw["Close"].to_frame(name=assets[0]).dropna().ffill().bfill()
    close = close.dropna(how="any")
    close.index = close.index.tz_convert("UTC")
    last_ts = close.index[-1]
    print(f"  Bars: {len(close)}  Latest: {last_ts.strftime('%Y-%m-%d %H:%M UTC')}")
    latest_prices = {a: float(close[a].iloc[-1]) for a in assets}
    sym_prices    = dict(zip(syms, [latest_prices[a] for a in assets]))

    # ── State ─────────────────────────────────────────────────────────────────
    state = load_state()
    if state is None:
        print("\n[3] First run — warming up ODE engines ...")
        state = init_state(cfg, close)
        save_state(state)
        blend_eq = alpha * state["engine_A"]["equity"] + (1 - alpha) * state["engine_B"]["equity"]
        print(f"  Warmed up on {state['total_bars']} bars. Blend equity: ${blend_eq:,.0f}")
        print("  Schedule hourly to begin live signal + order placement.")
        print(BAR)
        return

    last_processed = pd.Timestamp(state["last_ts"])
    if last_processed.tzinfo is None:
        last_processed = last_processed.tz_localize("UTC")
    new_bars = close[close.index > last_processed]

    if len(new_bars) == 0:
        eng_A    = state["engine_A"]
        eng_B    = state["engine_B"]
        blend_eq = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
        print(f"\n  No new bars. Blend equity: ${blend_eq:,.2f}  "
              f"A={'HALTED' if eng_A['halted'] else 'ok'}  "
              f"B={'HALTED' if eng_B['halted'] else 'ok'}")
        print(BAR)
        return

    print(f"\n[3] Processing {len(new_bars)} new bar(s) ...")
    alerts: list[tuple[str, str]] = []
    prev_prices = state["last_prices"]

    for bar_ts, row_close in new_bars.iterrows():
        ts_str  = bar_ts.strftime("%Y-%m-%d %H:%M UTC")
        prices  = {a: float(row_close[a]) for a in assets}
        r_today = np.array([np.log(prices[a] / max(prev_prices[a], EPS)) for a in assets])

        # Engine A
        eng_A    = state["engine_A"]
        ph_A     = eng_A["price_history"]
        for a in assets:
            ph_A[a].append(prices[a])
            if len(ph_A[a]) > sc["COV_WINDOW_BARS"] + 1:
                ph_A[a].pop(0)
        B_A = build_return_buffer(ph_A, assets)
        if len(B_A) >= max(10, na + 2):
            yA, rhsA, gammaA, wA = ode_step(B_A, eng_A["y"], ecfg_A["kappa_max"], na)
        else:
            yA, rhsA, gammaA, wA = eng_A["y"], 0.0, 0.0, np.ones(na) / na
        eng_A["y"] = yA
        halt_A, evt_A = check_cb(eng_A, ecfg_A, sc["CB_HALT"], sc["CB_RESUME"], rhsA, na)
        kA = 1.0 / (1.0 + ecfg_A["omega_a"] * max(gammaA * rhsA, 0.0)) / (1.0 + ecfg_A["curv_b"] * max(rhsA, 0.0))
        retA = 0.0 if halt_A else max(sc["K_NORMAL"] * kA * float(wA @ r_today) - sc["RT_BPS"] / 1e4, -0.95)
        eng_A["equity"] = eng_A["equity"] * (1 + retA)
        eng_A["peak_alltime"] = max(eng_A["peak_alltime"], eng_A["equity"])
        eng_A["peak_window"]  = max(eng_A["peak_window"],  eng_A["equity"])

        # Engine B
        eng_B    = state["engine_B"]
        ph_B     = eng_B["price_history"]
        for a in assets:
            ph_B[a].append(prices[a])
            if len(ph_B[a]) > sc["COV_WINDOW_BARS"] + 1:
                ph_B[a].pop(0)
        B_B = build_return_buffer(ph_B, assets)
        if len(B_B) >= max(10, na + 2):
            yB, rhsB, gammaB, wB = ode_step(B_B, eng_B["y"], ecfg_B["kappa_max"], na)
        else:
            yB, rhsB, gammaB, wB = eng_B["y"], 0.0, 0.0, np.ones(na) / na
        eng_B["y"] = yB
        halt_B, evt_B = check_cb(eng_B, ecfg_B, sc["CB_HALT"], sc["CB_RESUME"], rhsB, na)
        kB = 1.0 / (1.0 + ecfg_B["omega_a"] * max(gammaB * rhsB, 0.0)) / (1.0 + ecfg_B["curv_b"] * max(rhsB, 0.0))
        retB = 0.0 if halt_B else max(sc["K_NORMAL"] * kB * float(wB @ r_today) - sc["RT_BPS"] / 1e4, -0.95)
        eng_B["equity"] = eng_B["equity"] * (1 + retB)
        eng_B["peak_alltime"] = max(eng_B["peak_alltime"], eng_B["equity"])
        eng_B["peak_window"]  = max(eng_B["peak_window"],  eng_B["equity"])

        blend_ret = alpha * retA + (1 - alpha) * retB
        blend_eq  = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
        blend_peak= alpha * eng_A["peak_alltime"] + (1 - alpha) * eng_B["peak_alltime"]
        blend_dd  = max(0.0, 1.0 - blend_eq / max(blend_peak, EPS))

        # Blended weights for order placement
        w_blend = alpha * wA + (1 - alpha) * wB
        k_blend = alpha * kA + (1 - alpha) * kB

        # ── BINANCE ORDERS ─────────────────────────────────────────────────────
        orders_placed = []
        if binance:
            bn_balance = get_futures_balance(binance)
            trade_usdt = bn_balance * sc["trading_fraction"]
            positions  = get_futures_positions(binance, syms)

            both_halted = halt_A and halt_B

            if both_halted:
                closed = close_all_futures(binance, syms, positions)
                orders_placed = closed
            else:
                # Compute target quantities
                targets: dict[str, float] = {}
                for i, (a, sym) in enumerate(zip(assets, syms)):
                    price_sym = prices[a]
                    notional  = float(w_blend[i]) * sc["K_NORMAL"] * k_blend * trade_usdt
                    targets[sym] = notional / max(price_sym, EPS)

                orders_placed = place_futures_orders(
                    binance, syms, targets, positions,
                    sc["min_order_usdt"], sym_prices
                )

        # Log
        note = " | ".join(filter(None, [evt_A, evt_B]))
        row  = dict(
            datetime_utc       = ts_str,
            btc_close          = round(prices.get("BTC-USD", 0), 2),
            eth_close          = round(prices.get("ETH-USD", 0), 2),
            sol_close          = round(prices.get("SOL-USD", 0), 2),
            blend_w_BTC        = round(float(w_blend[0]), 4),
            blend_w_ETH        = round(float(w_blend[1]), 4),
            blend_w_SOL        = round(float(w_blend[2]), 4),
            target_BTC_usdt    = round(float(w_blend[0]) * sc["K_NORMAL"] * k_blend * bn_balance * sc["trading_fraction"], 2),
            target_ETH_usdt    = round(float(w_blend[1]) * sc["K_NORMAL"] * k_blend * bn_balance * sc["trading_fraction"], 2),
            target_SOL_usdt    = round(float(w_blend[2]) * sc["K_NORMAL"] * k_blend * bn_balance * sc["trading_fraction"], 2),
            rhs_A              = round(rhsA, 4),
            rhs_B              = round(rhsB, 4),
            eng_A_halted       = int(halt_A),
            eng_B_halted       = int(halt_B),
            ret_blend_pct      = round(blend_ret * 100, 4),
            paper_equity       = round(blend_eq, 2),
            binance_usdt_balance = round(bn_balance, 2),
            orders_placed      = len(orders_placed),
            note               = note,
        )
        append_log(row)

        both_tag = " [BOTH HALTED]" if (halt_A and halt_B) else (" [A]" if halt_A else (" [B]" if halt_B else ""))
        print(f"  {ts_str}  ret={blend_ret*100:>+6.3f}%  blend=${blend_eq:>9,.0f}"
              f"  DD={blend_dd*100:.1f}%  orders={len(orders_placed)}{both_tag}"
              + (f"  ** {note} **" if note else ""))

        # Alerts
        al = cfg["alerts"]
        for ek, ev, eq_e in [("A", evt_A, eng_A["equity"]), ("B", evt_B, eng_B["equity"])]:
            if ev and "CB_FIRED" in ev and al.get("on_cb_fire"):
                body = (f"CB FIRED Engine {ek}\nTime: {ts_str}\n"
                        f"Engine equity: ${eq_e:,.2f}\nBlend equity: ${blend_eq:,.2f}\n"
                        f"Blend DD: {blend_dd:.2%}\nBinance USDT: ${bn_balance:,.2f}")
                alerts.append((f"CB FIRED Eng {ek} {ts_str[:16]}", body))
            if ev and "CB_RESUMED" in ev and al.get("on_cb_resume"):
                body = f"CB RESUMED Engine {ek}\nTime: {ts_str}\nBlend equity: ${blend_eq:,.2f}"
                alerts.append((f"CB RESUMED Eng {ek} {ts_str[:16]}", body))

        prev_prices = prices
        state["total_bars"] = state.get("total_bars", 0) + 1

    state["last_ts"]     = str(new_bars.index[-1])
    state["last_prices"] = {a: float(new_bars.iloc[-1][a]) for a in assets}
    save_state(state)

    # ── Final status ──────────────────────────────────────────────────────────
    eng_A    = state["engine_A"]
    eng_B    = state["engine_B"]
    blend_eq = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
    blend_pk = alpha * eng_A["peak_alltime"] + (1 - alpha) * eng_B["peak_alltime"]

    print(f"\n[4] Status")
    print(f"  Blend equity : ${blend_eq:,.2f}  DD={max(0,1-blend_eq/blend_pk):.2%}")
    print(f"  Engine A     : ${eng_A['equity']:,.2f}  {'HALTED' if eng_A['halted'] else 'active'}")
    print(f"  Engine B     : ${eng_B['equity']:,.2f}  {'HALTED' if eng_B['halted'] else 'active'}")
    if binance:
        bn_balance = get_futures_balance(binance)
        pos = get_futures_positions(binance, syms)
        print(f"  Binance USDT : ${bn_balance:,.2f}")
        for sym in syms:
            print(f"    {sym}: {pos[sym]:+.4f} contracts")

    if alerts:
        print(f"\n[5] Sending {len(alerts)} email(s) ...")
        for subj, body in alerts:
            send_email(cfg, subj, body)

    print(f"\n  Log  : {LOG_F}")
    print(f"  State: {STATE_F}")
    print(BAR)


if __name__ == "__main__":
    main()
