"""
direction_signals.py
====================
Standalone module: compute all validated direction signals from research.
Drop this file into C:\amttp\research\adaptive-friction\deploy\v69_exact\
and import from any v-series script.

VALIDATED SIGNALS (block bootstrap, h=6h, n_eff>=30, p<0.05):

  Priority  Name              Acc    Gate%   Gate condition
  ──────────────────────────────────────────────────────────
  1  dir_loVol_pitch      65.2%    3%   low-vol + pitch+f
  2  dir_hurst_mom        61.6%    3%   Hurst trending + full_gate
  3  dir_majcoh_hiVol     60.5%    8%   maj_coh × high-vol + fired
  4  dir_majcoh_mom24     61.2%    8%   maj_coh × mom24 + fired
  5  dir_DMD_majcoh       59.8%    9%   DMD × maj_coh + pre_escape
  6  dir_majcoh           59.5%    8%   majority-vote coh + fired
  7  dir_majcoh_mom6      59.8%    8%   maj_coh × mom6 + fired
  8  dir_F2               57.2%    8%   G̃·ΔX 64d + fired
  9  dir_B1               55.5%    9%   sign(B1) + pre_escape
  10 dir_unconditional    53.6%  100%   maj_coh unconditional (always-on sizing)

USAGE IN v36 / v68:
  from direction_signals import compute_direction_signals
  # At the end of compute_intraday_signals, call:
  dir_df = compute_direction_signals(X_panel, df_1h, sig_df, M, cal_mask)
  # Then use dir_df columns as direction multipliers on base_pnl

Author:  Research session June 2026
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import time
import warnings
warnings.filterwarnings('ignore')

from collapse_geometry import MasterOperator, Snapshot
from scipy.signal import hilbert


# ── Calibrated constants (from v36 calibration on 2022 training window) ──
E_STAR   = 72.773
SIGMA_N  = 23.562
A_FIRE_THRESH = 0.65    # z-scored delta_A threshold for 'fired' gate


def _rolling_hurst(series: pd.Series, win: int = 168, step: int = 4) -> np.ndarray:
    """Rolling Hurst exponent via R/S analysis."""
    vals = series.values.astype(float)
    T    = len(vals)
    out  = np.full(T, 0.5)
    for t in range(win, T, step):
        seg = vals[t - win:t]
        try:
            mu  = seg.mean()
            dev = np.cumsum(seg - mu)
            R   = dev.max() - dev.min()
            S   = seg.std() + 1e-12
            out[t:t + step] = np.log(R / S) / np.log(len(seg))
        except Exception:
            pass
    return pd.Series(out).ffill().values


def _dmd_direction(mat: np.ndarray, r: int = 4) -> float:
    """Dynamic Mode Decomposition leading eigenfunction sign."""
    X1 = mat[:, :-1]; X2 = mat[:, 1:]
    U, S, Vt = np.linalg.svd(X1, full_matrices=False)
    rr = min(r, len(S))
    U  = U[:, :rr]; S  = S[:rr]; Vt = Vt[:rr, :]
    At = U.T @ X2 @ Vt.T @ np.diag(1.0 / np.maximum(S, 1e-12))
    try:
        evl, evc = np.linalg.eig(At)
        il  = np.argmax(np.abs(evl))
        phi = (U @ evc[:, il]).real
        return float(np.sign(phi).mean())
    except Exception:
        return 0.0


def compute_direction_signals(
    X_panel:  np.ndarray,
    df_1h:    pd.DataFrame,
    sig_df:   pd.DataFrame,
    M:        MasterOperator,
    cal_mask: np.ndarray,
) -> pd.DataFrame:
    """
    Compute all validated direction signals.

    Parameters
    ----------
    X_panel  : (T, N, d) state panel — same as passed to compute_intraday_signals
    df_1h    : hourly OHLCV DataFrame (needs ret_btc, ret_eth columns)
    sig_df   : output of compute_intraday_signals (needs e_t, gamma_star,
               size_mult, delta_A, delta_G, G_norm columns)
    M        : calibrated MasterOperator
    cal_mask : boolean array length T, True for calibration bars

    Returns
    -------
    pd.DataFrame with columns:
        dir_loVol_pitch     — best champion boost (65.2%, 3% gate)
        dir_hurst_mom       — Hurst×momentum (61.6%, 3% gate)
        dir_majcoh_hiVol    — maj_coh × high-vol (60.5%, 8% gate)
        dir_majcoh_mom24    — maj_coh × 24h mom (61.2%, 8% gate)
        dir_DMD_majcoh      — DMD × maj_coh (59.8%, 9% gate)
        dir_majcoh          — majority vote coherent (59.5%, 8% gate)
        dir_majcoh_mom6     — maj_coh × 6h mom (59.8%, 8% gate)
        dir_F2              — G̃·ΔX 64d (57.2%, 8% gate)
        dir_B1              — sign(B1) (55.5%, 9% gate)
        dir_unconditional   — always-on sizing (53.6%, 100%)
        fired               — activity gate boolean
        pre_escape          — pre-escape gate boolean
        full_gate           — full gate boolean
        pitch_gate          — pitchfork gate boolean
        lo_vol              — low-vol regime boolean
        hi_vol              — high-vol regime boolean
        trending            — Hurst trending regime boolean
    """
    T   = len(X_panel)
    idx = df_1h.index
    N, d = X_panel.shape[1], X_panel.shape[2]
    X_flat = X_panel.reshape(T, N * d)
    NC = 4

    r_btc = df_1h['ret_btc'].fillna(0).values
    r_eth = df_1h['ret_eth'].fillna(0).values
    lp_btc = np.log(np.maximum(np.cumprod(1 + r_btc), 1e-12))
    lp_eth = np.log(np.maximum(np.cumprod(1 + r_eth), 1e-12))

    # ── Pull existing signals from sig_df ────────────────────────────────
    e_t      = sig_df['e_t'].values if 'e_t' in sig_df.columns else np.zeros(T)
    lam      = sig_df['size_mult'].values if 'size_mult' in sig_df.columns else np.ones(T)
    dlam     = np.diff(lam, prepend=lam[0])
    delta_A  = sig_df['delta_A'].values if 'delta_A' in sig_df.columns else np.zeros(T)
    B1_col   = 'B1_btc_agent0'

    # ── Calibration statistics ────────────────────────────────────────────
    cal_idx = np.where(cal_mask)[0]

    # Normalise delta_A
    mu_A = delta_A[cal_idx].mean(); sd_A = delta_A[cal_idx].std() + 1e-9
    a_A  = (delta_A - mu_A) / sd_A

    # ── Core gates ────────────────────────────────────────────────────────
    fired      = (pd.Series(a_A, index=idx).shift(1).fillna(0) > A_FIRE_THRESH).values
    pre_escape = (lam > 0.3) & (dlam >= 0) & (e_t > 0.5 * E_STAR)
    full_gate  = pre_escape & fired
    lam_dist   = np.abs(lam - 0.5)
    pitch_thr  = np.percentile(lam_dist[cal_idx], 33)
    pitch_gate = (lam_dist < pitch_thr) & (dlam >= 0) & fired

    # ── Volatility regime ─────────────────────────────────────────────────
    s_btc  = pd.Series(r_btc, index=idx)
    vol6   = s_btc.rolling(6,  min_periods=2).std().fillna(1e-6)
    vol72  = s_btc.rolling(72, min_periods=10).std().fillna(1e-6)
    vol_ratio = (vol6 / vol72)
    vol_med   = vol_ratio.rolling(500, min_periods=60).median()
    lo_vol    = (vol_ratio < vol_med).values
    hi_vol    = ~lo_vol

    # ── Hurst exponent ────────────────────────────────────────────────────
    H        = _rolling_hurst(s_btc, win=168, step=4)
    trending = H > 0.55
    meanrev  = H < 0.45

    # ── Price momentum ────────────────────────────────────────────────────
    mom6  = np.sign(pd.Series(lp_btc, index=idx).diff(6).fillna(0).values)
    mom24 = np.sign(pd.Series(lp_btc, index=idx).diff(24).fillna(0).values)

    # ── 64d BSDT signals ──────────────────────────────────────────────────
    print("  [dir] Computing 64d BSDT direction signals...")
    t0 = time.time()

    JdX   = np.zeros((T, NC))
    g_arr = np.zeros((T, NC))
    C5    = np.zeros(T)
    F2    = np.zeros(T)
    FTLE  = np.zeros(T)
    ftle_acc = np.zeros(N * d)
    B1   = np.zeros(T)

    WIN_DMD = 48
    dmd_sig = np.zeros(T)
    price_mat = np.vstack([lp_btc, lp_eth])

    STRIDE = 2
    for t in range(2, T, STRIDE):
        dX  = X_flat[t] - X_flat[t - 1]
        ndX = np.linalg.norm(dX) + 1e-12
        dX_n = dX / ndX
        try:
            snap = Snapshot(
                X       = X_panel[t],
                X_prev  = X_panel[t - 1],
                history = X_panel[max(0, t - 12):t],
            )
            # Full Jacobian stack (4, N*d)
            Js  = M.bsdt.jacobians_stacked(snap).reshape(NC, N * d)
            g   = M.mfls.channel_gradient(snap)          # (4,)
            jdx = Js @ dX_n                              # (4,)
            JdX[t - STRIDE + 1:t + 1] = jdx
            g_arr[t - STRIDE + 1:t + 1] = g
            C5[t - STRIDE + 1:t + 1]  = np.sign(g @ jdx)

            # G̃ · ΔX (64d collapse direction · last move)
            Gt = M.collapse_direction_state(snap).reshape(-1)
            F2[t - STRIDE + 1:t + 1] = np.sign(Gt @ dX_n)

            # B1 = G̃ · ΔX_prev (previous bar, same as geometry CSV)
            if t >= 3:
                dX_prev = X_flat[t - 1] - X_flat[t - 2]
                ndXp    = np.linalg.norm(dX_prev) + 1e-12
                B1[t - STRIDE + 1:t + 1] = float(Gt @ (dX_prev / ndXp))

            # FTLE
            Fm  = M.force(snap).reshape(-1)
            nF  = np.linalg.norm(Fm) + 1e-12
            ftle_acc = 0.9 * ftle_acc + 0.1 * (Fm / nF)
            nfa = np.linalg.norm(ftle_acc) + 1e-12
            FTLE[t - STRIDE + 1:t + 1] = np.sign((ftle_acc / nfa) @ (Fm / nF))

        except Exception:
            pass

        # DMD (every 4 bars)
        if t % 4 == 0 and t > WIN_DMD:
            try:
                dmd_sig[t - 3:t + 1] = _dmd_direction(price_mat[:, t - WIN_DMD:t], r=2)
            except Exception:
                pass

    print(f"  [dir] 64d pass done ({time.time() - t0:.1f}s)")

    # ── Majority vote ─────────────────────────────────────────────────────
    vsum     = np.sign(JdX).sum(axis=1)
    majority = np.sign(vsum) * np.where(np.abs(vsum) >= 2, 1.0, 0.0)

    # ── Coherence with B1 ─────────────────────────────────────────────────
    maj_coh = np.where(np.sign(majority) == np.sign(B1), majority, 0.0)

    # ── Hurst × momentum ─────────────────────────────────────────────────
    hurst_mom6 = np.where(trending, mom6, np.where(meanrev, -mom6, 0.0))

    # ── All direction signals ─────────────────────────────────────────────
    # 1. Low-vol × B1 at pitch+f gate  (65.2%, 3%)
    dir_loVol_pitch  = np.where(lo_vol, np.sign(B1), 0.0)
    # (gate enforced externally: pitch_gate)

    # 2. Hurst×mom at full_gate  (61.6%, 3%)
    dir_hurst_mom    = hurst_mom6

    # 3. maj_coh × high-vol at fired  (60.5%, 8%)
    dir_majcoh_hiVol = np.where(hi_vol, maj_coh, 0.0)

    # 4. maj_coh × mom24 at fired  (61.2%, 8%)
    dir_majcoh_mom24 = np.where(np.sign(maj_coh) == mom24, maj_coh, 0.0)

    # 5. DMD × maj_coh at pre_escape  (59.8%, 9%)
    dir_DMD_majcoh   = np.where(np.sign(dmd_sig) == np.sign(maj_coh), maj_coh, 0.0)

    # 6. maj_coh at fired  (59.5%, 8%)
    dir_majcoh       = maj_coh

    # 7. maj_coh × mom6 at fired  (59.8%, 8%)
    dir_majcoh_mom6  = np.where(np.sign(maj_coh) == mom6, maj_coh, 0.0)

    # 8. F2 = G̃·ΔX at fired  (57.2%, 8%)
    dir_F2           = F2

    # 9. B1 at pre_escape  (55.5%, 9%)
    dir_B1           = np.sign(B1)

    # 10. Always-on unconditional  (53.6%, 100%)
    dir_unconditional = maj_coh

    out = pd.DataFrame({
        'dir_loVol_pitch':   dir_loVol_pitch,
        'dir_hurst_mom':     dir_hurst_mom,
        'dir_majcoh_hiVol':  dir_majcoh_hiVol,
        'dir_majcoh_mom24':  dir_majcoh_mom24,
        'dir_DMD_majcoh':    dir_DMD_majcoh,
        'dir_majcoh':        dir_majcoh,
        'dir_majcoh_mom6':   dir_majcoh_mom6,
        'dir_F2':            dir_F2,
        'dir_B1':            dir_B1,
        'dir_unconditional': dir_unconditional,
        # gates as booleans
        'gate_fired':        fired.astype(float),
        'gate_pre_escape':   pre_escape.astype(float),
        'gate_full':         full_gate.astype(float),
        'gate_pitch':        pitch_gate.astype(float),
        'gate_lo_vol':       lo_vol.astype(float),
        'gate_hi_vol':       hi_vol.astype(float),
        'gate_trending':     trending.astype(float),
        # raw intermediates
        'B1_computed':       B1,
        'maj_coh_raw':       maj_coh,
        'F2_raw':            F2,
        'FTLE_raw':          FTLE,
        'DMD_raw':           dmd_sig,
    }, index=idx)

    return out


def apply_direction_to_pnl(
    base_pnl:  pd.Series,
    dir_df:    pd.DataFrame,
    mode:      str = 'champion_boost',
    K_boost:   float = 1.65,
) -> dict[str, pd.Series]:
    """
    Apply direction signals to an existing base PnL series.

    mode options:
      'champion_boost'  — multiply existing pnl by K_boost when champion fires
      'direction_gate'  — go flat when direction disagrees with pnl direction
      'direction_flip'  — flip position sign based on direction signal
      'full_stack'      — use best direction per regime stacked in priority order

    Returns dict of named PnL series.
    """
    base = base_pnl.fillna(0)
    d    = dir_df.reindex(base.index, method='ffill').fillna(0)
    b    = base.values

    results = {}

    if mode in ('champion_boost', 'full_stack'):
        # Champion boost: when highest-accuracy signal fires, amplify
        # dir_loVol_pitch fires rarely (3%) but at 65.2% — use as multiplier
        boost = np.where(
            (d['gate_pitch'].shift(1).fillna(0) > 0) &
            (d['gate_lo_vol'].shift(1).fillna(0) > 0) &
            (d['dir_loVol_pitch'].shift(1).fillna(0) != 0),
            K_boost, 1.0
        )
        results['champion_boost'] = pd.Series(b * boost, index=base.index)

    if mode in ('direction_gate', 'full_stack'):
        # Wide gate: go flat when maj_coh × mom24 | fired disagrees
        d_wide = d['dir_majcoh_mom24'].shift(1).fillna(0)
        gate   = d['gate_fired'].shift(1).fillna(0)
        # Only apply gate when fired; when not fired, pass through
        scale  = np.where(gate > 0,
                          np.where(d_wide == 0, 0.5, 1.0),   # flat when no signal
                          1.0)
        results['direction_gate'] = pd.Series(b * scale, index=base.index)

    if mode in ('direction_flip', 'full_stack'):
        # Use direction signal to flip position sign
        # Best wide-coverage: dir_majcoh at fired gate (59.5%, 8%)
        d_sig  = d['dir_majcoh'].shift(1).fillna(0)
        gate   = d['gate_fired'].shift(1).fillna(0)
        flip   = np.where(gate > 0,
                          np.where(d_sig != 0, np.sign(d_sig.values), np.sign(b)),
                          np.sign(b))
        results['direction_flip'] = pd.Series(np.abs(b) * flip, index=base.index)

    if mode == 'full_stack':
        # Full priority stack: apply all signals in priority order
        # Each fires in its own regime; stack them
        boost = np.ones(len(b))

        # Layer 1: champion (3% bars, 65.2%)
        l1 = ((d['gate_pitch'].shift(1).fillna(0) > 0) &
              (d['gate_lo_vol'].shift(1).fillna(0) > 0) &
              (d['dir_loVol_pitch'].shift(1).fillna(0) != 0))
        boost = np.where(l1, K_boost, boost)

        # Layer 2: Hurst (3% bars, 61.6%)
        l2 = ((d['gate_full'].shift(1).fillna(0) > 0) &
              (d['gate_trending'].shift(1).fillna(0) > 0) &
              (d['dir_hurst_mom'].shift(1).fillna(0) != 0))
        boost = np.where(l2 & ~l1, 1.4, boost)

        # Layer 3: wide gate (8% bars, 60.5%)
        l3 = ((d['gate_fired'].shift(1).fillna(0) > 0) &
              (d['dir_majcoh_hiVol'].shift(1).fillna(0) != 0))
        dir3 = np.sign(d['dir_majcoh_hiVol'].shift(1).fillna(0).values)
        scale3 = np.where(l3 & ~l1 & ~l2,
                          np.where(dir3 != 0, dir3, 1.0), 1.0)
        boost = boost * np.where(l3 & ~l1 & ~l2, np.abs(scale3), 1.0)

        results['full_stack'] = pd.Series(b * boost, index=base.index)

    return results
