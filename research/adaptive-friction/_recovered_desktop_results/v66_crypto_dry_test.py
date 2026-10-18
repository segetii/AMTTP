# -*- coding: utf-8 -*-
"""
v66_crypto_dry_test.py  —  CGS/CEK-v4 Crypto Dual-Engine Paper Trading
=======================================================================

Run EVERY HOUR (or on-demand — it catches up on all missed bars).

Implements the v62 BIG WIN architecture:
    EQ_blend = alpha * EQ_A + (1 - alpha) * EQ_B
    EQ_A  =  V55_Final  engine  (kappa_max=None, rhs filter ON,  G2.4 immediate)
    EQ_B  =  V55_LowDD  engine  (kappa_max=10,   rhs filter OFF, G2.4 lock=500 bars)
    alpha = 0.70   (70% Final, 30% LowDD)
    Assets: BTC-USD, ETH-USD, SOL-USD  (hourly bars)
    K_NORMAL = 6.5   CB_HALT = 8%   CB_RESUME = 4%

Key difference from v65 equity:
  - Two independent ODE states and CB states (one per engine)
  - Hourly bars (24 per day) vs daily bars
  - Blend equity = weighted sum of two independent equity curves
  - G2.4 CB override + RHS filter on Engine A

Scheduling (run automatically every hour)
─────────────────────────────────────────
  Windows Task Scheduler:
    1. Open Task Scheduler -> Create Basic Task
    2. Name: "CGS Crypto DryTest"
    3. Trigger: Daily -> repeat every 1 hour
    4. Action -> Start a program:
       Program : C:\\Users\\Administrator\\AppData\\Local\\Programs\\Python\\Python313\\python.exe
       Arguments: C:\\Users\\Administrator\\Desktop\\results\\v66_crypto_dry_test.py
    5. Finish

  Or run manually any time (catches up on all missed hourly bars):
    python v66_crypto_dry_test.py

First run
─────────
  Downloads up to 730 days of hourly BTC/ETH/SOL data via yfinance.
  Warms up both ODE engines on full history.
  Sets initial paper equity = INIT * alpha  and  INIT * (1-alpha) per engine.
  Saves state. Subsequent runs process only new bars.

Files
─────
  v66_crypto_dry_test_config.json   — parameters + email credentials
  v66_crypto_dry_test_state.json    — persisted ODE + CB state for both engines
  v66_crypto_dry_test_log.csv       — one row per hourly bar
"""
from __future__ import annotations

import csv
import io
import json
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

if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT     = Path(__file__).parent
CONFIG_F = ROOT / "v66_crypto_dry_test_config.json"
STATE_F  = ROOT / "v66_crypto_dry_test_state.json"
LOG_F    = ROOT / "v66_crypto_dry_test_log.csv"

BAR = "=" * 80
EPS = 1e-12

LOG_COLS = [
    "datetime_utc",
    "btc_close", "eth_close", "sol_close",
    "eng_A_halted", "eng_B_halted", "blend_halted",
    "w_BTC_A", "w_ETH_A", "w_SOL_A",
    "w_BTC_B", "w_ETH_B", "w_SOL_B",
    "rhs_A", "rhs_B",
    "equity_A", "equity_B", "equity_blend",
    "ret_A_pct", "ret_B_pct", "ret_blend_pct",
    "dd_A_pct", "dd_B_pct", "dd_blend_pct",
    "note",
]


# ════════════════════════════════════════════════════════════════════════════════
# CONFIG
# ════════════════════════════════════════════════════════════════════════════════

def load_config() -> dict:
    if not CONFIG_F.exists():
        raise FileNotFoundError(f"Config not found: {CONFIG_F}")
    with open(CONFIG_F) as f:
        return json.load(f)


# ════════════════════════════════════════════════════════════════════════════════
# EMAIL
# ════════════════════════════════════════════════════════════════════════════════

def send_email(cfg: dict, subject: str, body: str) -> bool:
    ec = cfg["email"]
    if not ec.get("enabled", False):
        return False
    if ec.get("sender_email", "").startswith("YOUR_"):
        print("  [EMAIL] Skipped — credentials not set in config.")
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
# GEOMETRY — same analytical ODE as v63/v65
# ════════════════════════════════════════════════════════════════════════════════

def regularise_g7(Sigma: np.ndarray, kappa_max: float) -> np.ndarray:
    vals, vecs = np.linalg.eigh(Sigma)
    min_v = float(vals[-1]) / kappa_max
    vals  = np.maximum(vals, min_v)
    S = (vecs * vals) @ vecs.T
    return 0.5 * (S + S.T)


def ode_step(buf: np.ndarray, y: np.ndarray, kappa_max, na: int):
    """
    Exact analytical ODE step on the standardised return buffer.
    Returns (y_new, rhs_norm, gamma, w_t).
    """
    std_v = buf.std(axis=0)
    std_v = np.where(std_v < EPS, EPS, std_v)
    B     = buf / std_v[None, :]
    mu    = B.mean(axis=0)

    Sigma = np.cov(B.T) + EPS * np.eye(na)
    if kappa_max is not None:
        Sigma = regularise_g7(Sigma, kappa_max)

    vals, vecs = np.linalg.eigh(Sigma)
    vals   = np.maximum(vals, EPS)
    inv_v  = 1.0 / vals
    Si     = (vecs * inv_v) @ vecs.T

    F        = Si @ (mu - y)
    rhs_norm = float(np.linalg.norm(F))
    gamma    = float(np.linalg.norm(y)) * rhs_norm

    decay = np.exp(-inv_v)
    z     = y - mu
    y_new = mu + vecs @ (decay * (vecs.T @ z))

    w_raw = (Si @ mu) / std_v
    w_abs = np.sum(np.abs(w_raw))
    w_t   = w_raw / w_abs if w_abs > EPS else np.ones(na) / na

    return y_new, rhs_norm, gamma, w_t


# ════════════════════════════════════════════════════════════════════════════════
# CB LOGIC — per-engine (includes G2.4 override + RHS filter)
# ════════════════════════════════════════════════════════════════════════════════

def check_cb(eng: dict, cfg: dict, ecfg: dict, rhs_norm: float) -> tuple[bool, str]:
    """
    Update CB state for one engine.
    eng    : engine-level state sub-dict (mutated in-place)
    cfg    : global config (CB_HALT, CB_RESUME, assets)
    ecfg   : engine-specific config (g24_eta, g24_lock, release_thr, release_ext)
    Returns (is_halted, event_str)
    """
    cb_halt   = cfg["CB_HALT"]
    cb_resume = cfg["CB_RESUME"]
    na        = len(cfg["assets"])
    g24_eta   = ecfg["g24_eta"]
    g24_lock  = ecfg["g24_lock"]
    rel_thr   = ecfg["release_thr"]
    rel_ext   = ecfg["release_ext"]
    c_sigma   = g24_eta * na

    eq     = eng["equity"]
    peak_w = eng["peak_window"]
    halted = eng["halted"]
    bh     = eng["bars_halted"]
    event  = ""

    cb_dd = max(0.0, 1.0 - eq / max(peak_w, EPS))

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

        # Drain rhs extension countdown if active
        rhs_extra = eng.get("rhs_extra", 0)
        if rhs_extra > 0:
            eng["rhs_extra"] -= 1
            # Forced wait — skip resume check
        else:
            std_resume = cb_dd <= cb_resume
            g24_resume = (bh >= g24_lock and
                          cb_dd <= cb_resume + c_sigma * bh)

            if std_resume or g24_resume:
                # RHS filter (Engine A only — rel_thr > 0)
                if rel_thr > 0.0 and rhs_norm >= rel_thr:
                    eng["rhs_extra"] = rel_ext  # extend halt
                else:
                    eng["halted"]      = False
                    eng["bars_halted"] = 0
                    eng["rhs_extra"]   = 0
                    reason = "G2.4" if (g24_resume and not std_resume) else "std"
                    event  = f"CB_RESUMED ({reason}, {bh}bars)"

    return eng["halted"], event


# ════════════════════════════════════════════════════════════════════════════════
# STATE
# ════════════════════════════════════════════════════════════════════════════════

def _empty_engine_state(init_equity: float) -> dict:
    return dict(
        y            = None,           # set after warmup
        equity       = init_equity,
        peak_alltime = init_equity,
        peak_window  = init_equity,
        halted       = False,
        bars_halted  = 0,
        rhs_extra    = 0,
        cb_events    = 0,
        price_history= {},
    )


def load_state() -> dict | None:
    if not STATE_F.exists():
        return None
    with open(STATE_F) as f:
        s = json.load(f)
    for eng_key in ("engine_A", "engine_B"):
        s[eng_key]["y"] = np.array(s[eng_key]["y"])
    return s


def save_state(state: dict) -> None:
    out = json.loads(json.dumps(state, default=str))
    for eng_key in ("engine_A", "engine_B"):
        out[eng_key]["y"] = state[eng_key]["y"].tolist()
    with open(STATE_F, "w") as f:
        json.dump(out, f, indent=2, default=str)


def build_return_buffer(ph: dict, assets: list[str]) -> np.ndarray:
    """Build log-return buffer from price history dict."""
    n = len(ph[assets[0]])
    na = len(assets)
    rows = []
    for t in range(1, n):
        row = np.array([
            np.log(ph[a][t] / max(ph[a][t - 1], EPS))
            for a in assets
        ])
        rows.append(row)
    return np.array(rows) if rows else np.zeros((1, na))


def init_state(cfg: dict, close: pd.DataFrame) -> dict:
    """
    First-run: warm up both engines on full history.
    Returns initial state dict.
    """
    assets      = cfg["assets"]
    na          = len(assets)
    cov_window  = cfg["COV_WINDOW_BARS"]
    alpha       = cfg["alpha"]
    init_total  = cfg["INIT"]
    init_A      = init_total * alpha
    init_B      = init_total * (1.0 - alpha)

    kappa_A = cfg["engines"]["V55_Final"]["kappa_max"]   # None
    kappa_B = cfg["engines"]["V55_LowDD"]["kappa_max"]   # 10

    R = np.diff(np.log(np.maximum(close[assets].values, EPS)), axis=0)
    n = len(R)

    yA = np.zeros(na)
    yB = np.zeros(na)
    buf: deque = deque(maxlen=cov_window)

    for i in range(n):
        buf.append(R[i])
        if len(buf) >= max(10, na + 2):
            yA, _, _, _ = ode_step(np.array(buf), yA, kappa_A, na)
            yB, _, _, _ = ode_step(np.array(buf), yB, kappa_B, na)

    # Price history tail (last cov_window+1 prices for log-return buffer)
    tail_len = min(cov_window + 1, len(close))
    ph_A: dict[str, list[float]] = {}
    ph_B: dict[str, list[float]] = {}
    for a in assets:
        tail = close[a].iloc[-tail_len:].tolist()
        ph_A[a] = tail
        ph_B[a] = list(tail)

    eng_A = _empty_engine_state(init_A)
    eng_A["y"]             = yA
    eng_A["price_history"] = ph_A

    eng_B = _empty_engine_state(init_B)
    eng_B["y"]             = yB
    eng_B["price_history"] = ph_B

    last_ts = str(close.index[-1])

    return dict(
        engine_A  = eng_A,
        engine_B  = eng_B,
        last_ts   = last_ts,
        last_prices = {a: float(close[a].iloc[-1]) for a in assets},
        total_bars  = n,
    )


# ════════════════════════════════════════════════════════════════════════════════
# PER-ENGINE DAY STEP
# ════════════════════════════════════════════════════════════════════════════════

def run_engine_bar(eng: dict, ecfg: dict, cfg: dict,
                   r_today: np.ndarray,
                   prices_today: dict[str, float]) -> tuple[float, float, np.ndarray, bool, str]:
    """
    One bar step for a single engine.
    Updates eng state in-place.
    Returns (port_ret, rhs_norm, w_t, is_halted, cb_event).
    """
    assets     = cfg["assets"]
    na         = len(assets)
    cov_window = cfg["COV_WINDOW_BARS"]
    K_normal   = cfg["K_NORMAL"]
    rt_bps     = cfg["RT_BPS"]
    kappa_max  = ecfg["kappa_max"]
    omega_a    = ecfg["omega_a"]
    curv_b     = ecfg["curv_b"]

    # Update price history
    ph = eng["price_history"]
    for a in assets:
        ph[a].append(prices_today[a])
        if len(ph[a]) > cov_window + 1:
            ph[a].pop(0)

    # Build return buffer
    B = build_return_buffer(ph, assets)

    # ODE step
    y = eng["y"]
    if len(B) >= max(10, na + 2):
        y_new, rhs_norm, gamma, w_t = ode_step(B, y, kappa_max, na)
    else:
        y_new    = y
        rhs_norm = 0.0
        gamma    = 0.0
        w_t      = np.ones(na) / na
    eng["y"] = y_new

    # CB check (before P&L)
    is_halted, cb_event = check_cb(eng, cfg, ecfg, rhs_norm)

    # P&L
    k_mult = 1.0
    if not is_halted:
        k_mult /= (1.0 + omega_a * max(gamma * rhs_norm, 0.0))
        k_mult /= (1.0 + curv_b  * max(rhs_norm, 0.0))

    unit_ret  = float(w_t @ r_today) - rt_bps / 1e4
    port_ret  = 0.0 if is_halted else max(K_normal * k_mult * unit_ret, -0.95)

    prev_eq = eng["equity"]
    new_eq  = prev_eq * (1.0 + port_ret)

    eng["equity"]       = new_eq
    eng["peak_alltime"] = max(eng["peak_alltime"], new_eq)
    eng["peak_window"]  = max(eng.get("peak_window", new_eq), new_eq)

    return port_ret, rhs_norm, w_t, is_halted, cb_event


# ════════════════════════════════════════════════════════════════════════════════
# CSV LOG
# ════════════════════════════════════════════════════════════════════════════════

def append_log(row: dict) -> None:
    is_new = not LOG_F.exists()
    with open(LOG_F, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLS, extrasaction="ignore")
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def read_log() -> pd.DataFrame:
    if not LOG_F.exists():
        return pd.DataFrame(columns=LOG_COLS)
    return pd.read_csv(LOG_F)


# ════════════════════════════════════════════════════════════════════════════════
# DAILY SUMMARY EMAIL
# ════════════════════════════════════════════════════════════════════════════════

def daily_summary_body(cfg: dict, state: dict) -> str:
    df = read_log()
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    today_rows = df[df["datetime_utc"].str.startswith(today)] if not df.empty else df
    day_ret = (today_rows["ret_blend_pct"].astype(float) / 100).add(1).prod() - 1 if not today_rows.empty else 0.0

    eng_A = state["engine_A"]
    eng_B = state["engine_B"]
    alpha = cfg["alpha"]
    blend_eq = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
    blend_peak = alpha * eng_A["peak_alltime"] + (1 - alpha) * eng_B["peak_alltime"]
    blend_dd = max(0.0, 1.0 - blend_eq / max(blend_peak, EPS))

    lines = [
        "CGS Crypto DryTest — Daily Summary",
        "=" * 40,
        f"Date (UTC)     : {today}",
        f"Today's return : {day_ret:.2%}  ({len(today_rows)} bars)",
        "",
        f"Blend equity   : ${blend_eq:,.2f}",
        f"Blend peak     : ${blend_peak:,.2f}",
        f"Blend DD       : {blend_dd:.2%}",
        "",
        f"Engine A (V55_Final   70%): eq=${eng_A['equity']:,.2f}  "
        f"{'HALTED' if eng_A['halted'] else 'active'}  CB#={eng_A.get('cb_events',0)}",
        f"Engine B (V55_LowDD   30%): eq=${eng_B['equity']:,.2f}  "
        f"{'HALTED' if eng_B['halted'] else 'active'}  CB#={eng_B.get('cb_events',0)}",
        "",
        f"Total bars processed: {state.get('total_bars', 0)}",
    ]
    return "\n".join(lines)


# ════════════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════════════

def main() -> None:
    print(BAR)
    print("  CGS / CEK-v4  CRYPTO DRY TEST  (Dual-Engine Blend v62)")
    print(f"  Run at: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(BAR)

    cfg    = load_config()
    assets = cfg["assets"]
    alpha  = cfg["alpha"]
    ecfg_A = cfg["engines"]["V55_Final"]
    ecfg_B = cfg["engines"]["V55_LowDD"]

    # ── Fetch data ─────────────────────────────────────────────────────────────
    print("\n[1] Fetching hourly OHLCV (last 730 days) ...")
    # yfinance hourly: max period is 730 days
    raw = yf.download(
        assets,
        period="730d",
        interval="1h",
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"][assets].dropna(how="all").ffill().bfill()
    else:
        close = raw["Close"].to_frame(name=assets[0]).dropna().ffill().bfill()

    close.index = close.index.tz_convert("UTC")
    last_ts = close.index[-1]
    print(f"  Bars fetched  : {len(close)}")
    print(f"  Latest bar    : {last_ts.strftime('%Y-%m-%d %H:%M UTC')}")
    for a in assets:
        print(f"  {a:<10}: ${float(close[a].iloc[-1]):,.2f}")

    # ── State ─────────────────────────────────────────────────────────────────
    state = load_state()

    if state is None:
        print("\n[2] First run — warming up both ODE engines on full history ...")
        state = init_state(cfg, close)
        save_state(state)
        eng_A = state["engine_A"]
        eng_B = state["engine_B"]
        blend_eq = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
        print(f"  Bars used for warmup : {state['total_bars']}")
        print(f"  Engine A start equity: ${eng_A['equity']:,.0f}")
        print(f"  Engine B start equity: ${eng_B['equity']:,.0f}")
        print(f"  Blend start equity   : ${blend_eq:,.0f}")
        print(f"  State saved: {STATE_F}")
        print("\n  First-run complete. Schedule this script hourly for live tracking.")
        print(BAR)
        return

    # ── Find new bars ─────────────────────────────────────────────────────────
    last_processed = pd.Timestamp(state["last_ts"])
    # Timezone-align comparison
    if last_processed.tzinfo is None:
        last_processed = last_processed.tz_localize("UTC")
    new_bars = close[close.index > last_processed]

    if len(new_bars) == 0:
        eng_A = state["engine_A"]
        eng_B = state["engine_B"]
        blend_eq = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
        print(f"\n  No new bars since {last_processed.strftime('%Y-%m-%d %H:%M UTC')}.")
        print(f"  Blend equity: ${blend_eq:,.2f}  "
              f"A={'HALTED' if eng_A['halted'] else 'active'}  "
              f"B={'HALTED' if eng_B['halted'] else 'active'}")
        print(BAR)
        return

    print(f"\n[2] Processing {len(new_bars)} new hourly bar(s) ...")

    alerts: list[tuple[str, str]] = []
    prev_prices = state["last_prices"]
    al = cfg["alerts"]
    prev_bar_ts = last_processed
    daily_logged: set[str] = set()

    for bar_ts, row_close in new_bars.iterrows():
        ts_str  = bar_ts.strftime("%Y-%m-%d %H:%M UTC")
        prices  = {a: float(row_close[a]) for a in assets}
        r_today = np.array([
            np.log(prices[a] / max(prev_prices[a], EPS))
            for a in assets
        ])

        # Engine A
        ret_A, rhs_A, w_A, halt_A, evt_A = run_engine_bar(
            state["engine_A"], ecfg_A, cfg, r_today, prices
        )
        # Engine B
        ret_B, rhs_B, w_B, halt_B, evt_B = run_engine_bar(
            state["engine_B"], ecfg_B, cfg, r_today, prices
        )

        eng_A    = state["engine_A"]
        eng_B    = state["engine_B"]
        eq_A     = eng_A["equity"]
        eq_B     = eng_B["equity"]
        blend_eq = alpha * eq_A + (1 - alpha) * eq_B
        blend_ret = alpha * ret_A + (1 - alpha) * ret_B

        # Peaks + DD
        blend_peak = alpha * eng_A["peak_alltime"] + (1 - alpha) * eng_B["peak_alltime"]
        dd_A     = max(0.0, 1.0 - eq_A / eng_A["peak_alltime"])
        dd_B     = max(0.0, 1.0 - eq_B / eng_B["peak_alltime"])
        dd_blend = max(0.0, 1.0 - blend_eq / max(blend_peak, EPS))

        log_row = dict(
            datetime_utc   = ts_str,
            btc_close      = round(prices.get("BTC-USD", 0), 2),
            eth_close      = round(prices.get("ETH-USD", 0), 2),
            sol_close      = round(prices.get("SOL-USD", 0), 2),
            eng_A_halted   = int(halt_A),
            eng_B_halted   = int(halt_B),
            blend_halted   = int(halt_A and halt_B),
            w_BTC_A        = round(float(w_A[0]), 4),
            w_ETH_A        = round(float(w_A[1]), 4),
            w_SOL_A        = round(float(w_A[2]), 4),
            w_BTC_B        = round(float(w_B[0]), 4),
            w_ETH_B        = round(float(w_B[1]), 4),
            w_SOL_B        = round(float(w_B[2]), 4),
            rhs_A          = round(rhs_A, 4),
            rhs_B          = round(rhs_B, 4),
            equity_A       = round(eq_A, 2),
            equity_B       = round(eq_B, 2),
            equity_blend   = round(blend_eq, 2),
            ret_A_pct      = round(ret_A * 100, 4),
            ret_B_pct      = round(ret_B * 100, 4),
            ret_blend_pct  = round(blend_ret * 100, 4),
            dd_A_pct       = round(dd_A * 100, 2),
            dd_B_pct       = round(dd_B * 100, 2),
            dd_blend_pct   = round(dd_blend * 100, 2),
            note           = " | ".join(filter(None, [evt_A, evt_B])),
        )
        append_log(log_row)

        # Print to console (compact)
        evt_str = f"  ** {log_row['note']} **" if log_row["note"] else ""
        both_tag = " [BOTH HALTED]" if (halt_A and halt_B) else (
                   " [A halt]" if halt_A else (" [B halt]" if halt_B else ""))
        print(f"  {ts_str}  "
              f"ret={blend_ret*100:>+6.3f}%  "
              f"blend=${blend_eq:>10,.0f}  "
              f"DD={dd_blend*100:.1f}%{both_tag}{evt_str}")

        # Alert queueing
        for eng_key, evt, ret_e, eq_e in [
            ("A", evt_A, ret_A, eq_A),
            ("B", evt_B, ret_B, eq_B),
        ]:
            if evt and "CB_FIRED" in evt and al.get("on_cb_fire"):
                body = (
                    f"CIRCUIT BREAKER FIRED — Engine {eng_key}\n"
                    f"Time      : {ts_str}\n"
                    f"Engine    : {'V55_Final' if eng_key=='A' else 'V55_LowDD'}\n"
                    f"Equity    : ${eq_e:,.2f}\n"
                    f"Event     : {evt}\n"
                    f"Blend eq  : ${blend_eq:,.2f}\n"
                    f"Blend DD  : {dd_blend:.2%}\n\n"
                    f"Engine {eng_key} is now FLAT. Blend continues via the other engine."
                )
                alerts.append((f"CB FIRED Eng {eng_key} @ {ts_str[:16]}", body))

            if evt and "CB_RESUMED" in evt and al.get("on_cb_resume"):
                body = (
                    f"CIRCUIT BREAKER RESUMED — Engine {eng_key}\n"
                    f"Time      : {ts_str}\n"
                    f"Engine    : {'V55_Final' if eng_key=='A' else 'V55_LowDD'}\n"
                    f"Equity    : ${eq_e:,.2f}\n"
                    f"Event     : {evt}\n"
                )
                alerts.append((f"CB RESUMED Eng {eng_key} @ {ts_str[:16]}", body))

        if blend_ret >= al.get("on_big_hourly_gain", 1.0):
            body = f"Big gain: {blend_ret:.2%} in one hour\nTime: {ts_str}\nBlend equity: ${blend_eq:,.2f}"
            alerts.append((f"Big Gain +{blend_ret:.1%} @ {ts_str[:16]}", body))

        if blend_ret <= al.get("on_big_hourly_loss", -1.0):
            body = f"Big loss: {blend_ret:.2%} in one hour\nTime: {ts_str}\nBlend equity: ${blend_eq:,.2f}"
            alerts.append((f"Big Loss {blend_ret:.1%} @ {ts_str[:16]}", body))

        # Daily summary email (once per UTC calendar day, at midnight bar)
        bar_day = bar_ts.strftime("%Y-%m-%d")
        prev_day = prev_bar_ts.strftime("%Y-%m-%d")
        if bar_day != prev_day and bar_day not in daily_logged and al.get("daily_summary"):
            body = daily_summary_body(cfg, state)
            alerts.append((f"Daily Summary {prev_day}", body))
            daily_logged.add(bar_day)

        prev_prices = prices
        prev_bar_ts = bar_ts
        state["total_bars"] = state.get("total_bars", 0) + 1

    state["last_ts"]     = str(new_bars.index[-1])
    state["last_prices"] = {a: float(new_bars.iloc[-1][a]) for a in assets}
    save_state(state)

    # ── Final status ──────────────────────────────────────────────────────────
    eng_A    = state["engine_A"]
    eng_B    = state["engine_B"]
    blend_eq = alpha * eng_A["equity"] + (1 - alpha) * eng_B["equity"]
    blend_peak = alpha * eng_A["peak_alltime"] + (1 - alpha) * eng_B["peak_alltime"]
    blend_dd = max(0.0, 1.0 - blend_eq / max(blend_peak, EPS))

    print(f"\n[3] Status")
    print(f"  Blend equity   : ${blend_eq:,.2f}  (peak ${blend_peak:,.2f})")
    print(f"  Blend drawdown : {blend_dd:.2%}")
    print(f"\n  Engine A (V55_Final   {alpha:.0%}): ${eng_A['equity']:,.2f}  "
          f"DD={max(0,1-eng_A['equity']/eng_A['peak_alltime']):.2%}  "
          f"{'** HALTED **' if eng_A['halted'] else 'active'}  "
          f"CB#={eng_A.get('cb_events',0)}")
    print(f"  Engine B (V55_LowDD   {1-alpha:.0%}): ${eng_B['equity']:,.2f}  "
          f"DD={max(0,1-eng_B['equity']/eng_B['peak_alltime']):.2%}  "
          f"{'** HALTED **' if eng_B['halted'] else 'active'}  "
          f"CB#={eng_B.get('cb_events',0)}")

    # Latest portfolio weights (blend)
    df_log = read_log()
    if not df_log.empty:
        last = df_log.iloc[-1]
        print(f"\n  Portfolio weights (blend, K_normal={cfg['K_NORMAL']}x):")
        for a_short, a_full in zip(["BTC", "ETH", "SOL"], assets):
            wA = float(last.get(f"w_{a_short}_A", 0))
            wB = float(last.get(f"w_{a_short}_B", 0))
            w_blend = alpha * wA + (1 - alpha) * wB
            eff = w_blend * cfg["K_NORMAL"]
            print(f"    {a_full:<10}: blend_w={w_blend:.3f}  eff_exp={eff:.1%}")

    print(f"\n  Log : {LOG_F}  ({len(df_log)} rows)")
    print(f"  State: {STATE_F}")

    # ── Send emails ────────────────────────────────────────────────────────────
    if alerts:
        print(f"\n[4] Sending {len(alerts)} email alert(s) ...")
        for subj, body in alerts:
            send_email(cfg, subj, body)

    print(BAR)


if __name__ == "__main__":
    main()
