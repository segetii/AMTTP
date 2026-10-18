# -*- coding: utf-8 -*-
"""CGS Extensions I–VII — practical hooks for v62 champion testing."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma

from collapse_geometry import Snapshot


def euclidean_reeb_project(v: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Ext1: PEuc_ω v — Rule-2 Euclidean Reeb-blind projector."""
    R = np.asarray(R, dtype=float).reshape(-1)
    v = np.asarray(v, dtype=float).reshape(-1)
    rn = float(R @ R) + 1e-12
    return v - R * (float(R @ v) / rn)


def compute_ext1_reeb_directions(
    X_panel: np.ndarray,
    M,
    index: pd.DatetimeIndex,
    *,
    stride: int = 2,
) -> pd.Series:
    """Ext1: scalar direction from contact-projected 64D move (sign of G̃·P dX)."""
    T = len(X_panel)
    N, d = X_panel.shape[1], X_panel.shape[2]
    flat = X_panel.reshape(T, N * d)
    out = np.zeros(T)

    for t in range(2, T, stride):
        dX = flat[t] - flat[t - 1]
        nd = np.linalg.norm(dX) + 1e-12
        dX_n = dX / nd
        try:
            snap = Snapshot(
                X=X_panel[t],
                X_prev=X_panel[t - 1],
                history=X_panel[max(0, t - 12):t],
            )
            Gt = M.collapse_direction_state(snap).reshape(-1)
            dX_p = euclidean_reeb_project(dX_n, Gt)
            if np.linalg.norm(dX_p) > 1e-12:
                s = float(np.sign(Gt @ dX_p))
            else:
                s = 0.0
            out[t - stride + 1:t + 1] = s
        except Exception:
            pass

    return pd.Series(out, index=index, name="ext1_reeb_dir")


def fractional_regularise_sigma(
    Sigma: np.ndarray,
    kappa_max: float | None,
    *,
    q: float = 0.7,
    alpha: float = 0.12,
) -> tuple[np.ndarray, float]:
    """Ext2: G7 regularisation + fractional (Mittag-Leffler) eigenvalue memory."""
    from run_crypto_godmode_v38_ito_tightcb import regularise_sigma_g7

    if kappa_max is None:
        S = np.array(Sigma, copy=True)
        lam = 0.0
    else:
        S, lam = regularise_sigma_g7(Sigma, float(kappa_max))

    eigvals, eigvecs = np.linalg.eigh(S)
    mem = alpha ** q
    target = float(np.mean(eigvals))
    eigvals = (1.0 - mem) * eigvals + mem * target
    return eigvecs @ np.diag(eigvals) @ eigvecs.T, lam


def fisher_channel_weights(sig_df: pd.DataFrame, cal_mask: np.ndarray) -> np.ndarray:
    """Ext5: inverse-variance Fisher weights on 4 BSDT channels (proxy)."""
    names = ["delta_C", "delta_G", "delta_A", "delta_T"]
    w = np.ones(4)
    cal = np.asarray(cal_mask, dtype=bool)
    for i, c in enumerate(names):
        if c not in sig_df.columns:
            continue
        v = sig_df[c].values[cal]
        v = v[np.isfinite(v)]
        if len(v) > 10:
            w[i] = 1.0 / (float(np.var(v)) + 1e-9)
    w /= w.sum() + 1e-12
    return w


def compute_ext5_fisher_direction(
    dir_df: pd.DataFrame,
    sig_df: pd.DataFrame,
    cal_mask: np.ndarray,
) -> pd.Series:
    """Ext5: Fisher-weighted majority over channel signs (B1, maj_coh, F2, C5)."""
    w = fisher_channel_weights(sig_df, cal_mask)
    B1 = dir_df.get("dir_B1", pd.Series(0, index=dir_df.index)).values
    maj = dir_df.get("dir_majcoh", pd.Series(0, index=dir_df.index)).values
    F2 = dir_df.get("dir_F2", pd.Series(0, index=dir_df.index)).values
    # C5 proxy from gated B1 coherence
    C5 = np.sign(B1) * np.where(dir_df.get("gate_fired", 0).values > 0, 1.0, 0.0)
    stack = np.column_stack([B1, maj, F2, C5])
    score = (stack * w).sum(axis=1)
    d = np.sign(score) * (np.abs(score) > 0.25)
    return pd.Series(d, index=dir_df.index, name="ext5_fisher_dir")


def _eps_w(N: int, W: int, sigma: float = 1.0, delta: float = 0.01) -> float:
    """Ext6: Hanson-Wright certification radius."""
    return 2.0 * np.sqrt(2.0) * sigma * np.sqrt(np.log(max(N * (N - 1) / delta, 2.0)) / W)


def compute_beta0_star(
    df: pd.DataFrame,
    *,
    ret_cols: list[str] | None = None,
    W: int = 500,
    step: int = 24,
) -> pd.Series:
    """Ext6: persistence-weighted H0 proxy from rolling asset dissimilarity."""
    if ret_cols is None:
        ret_cols = [c for c in ("ret_btc", "ret_eth", "ret_sol") if c in df.columns]
    R = df[ret_cols].fillna(0.0)
    n = len(ret_cols)
    eps = _eps_w(n, W)
    cert = 2.0 * eps
    idx = df.index
    out = np.zeros(len(df))

    for t in range(W, len(df), step):
        win = R.iloc[t - W:t]
        if win.std().min() < 1e-12:
            continue
        corr = win.corr().values
        d = 1.0 - corr
        np.fill_diagonal(d, 0.0)
        tri = d[np.triu_indices(n, k=1)]
        lifetime = np.maximum(tri - cert, 0.0)
        beta = float(lifetime.sum())
        out[t - step + 1:t + 1] = beta

    s = pd.Series(out, index=idx).replace(0.0, np.nan).ffill().fillna(0.0)
    return s.rename("beta0_star")


def compute_dtop_normalized(beta0: pd.Series, cal_mask: np.ndarray) -> pd.Series:
    cal = beta0.values[np.asarray(cal_mask, dtype=bool)]
    mu = float(np.median(cal)) if len(cal) else 0.0
    sd = float(np.std(cal)) + 1e-9
    z = (beta0 - mu) / sd
    return z.rename("dtop_z")


def ext7_calibrated_cb(
    theta: float,
    e_bar: float,
    *,
    kappa0: float = 1.0,
    base_halt: float = 0.08,
    base_resume: float = 0.04,
) -> dict:
    """Ext7: map v5/v36 calibration constants to CB thresholds + rho."""
    rho = 2.0 * kappa0 ** 2 / (theta + e_bar + 1e-9)
    stress = theta / (theta + e_bar + 1e-9)
    cb_halt = float(np.clip(base_halt * (0.85 + 0.30 * stress), 0.055, 0.12))
    cb_resume = float(np.clip(cb_halt * (base_resume / base_halt), 0.025, cb_halt * 0.55))
    c_sigma = 2.0 * e_bar / (rho + 1e-9)
    return dict(
        cb_halt=cb_halt,
        cb_resume=cb_resume,
        rho=rho,
        c_sigma=c_sigma,
        beta=rho / 2.0,
    )


def compute_fiber_unit_scale(
    e_t: pd.Series,
    w_star: np.ndarray,
    index: pd.DatetimeIndex,
    test_ts: pd.Timestamp,
    *,
    eta: float = 0.015,
) -> pd.Series:
    """Ext3: 1/(1 + η√E_B√Ē_i) sizing — calm entities not flagged by macro stress."""
    E_b = (e_t / (e_t.rolling(500, min_periods=60).median() + 1e-9)).clip(0, 10).fillna(0)
    Ei = np.abs(w_star).mean(axis=1)
    Ei_s = pd.Series(Ei, index=index)
    Ei_n = Ei_s / (Ei_s.rolling(500, min_periods=60).median() + 1e-9)
    scale = 1.0 / (1.0 + eta * np.sqrt(E_b.clip(0)) * np.sqrt(Ei_n.clip(0)))
    scale = scale.where(index >= test_ts, 1.0)
    return scale.rename("fiber_scale")


def compute_ext7_brake_scale(
    e_t: pd.Series,
    theta: float,
    test_ts: pd.Timestamp,
) -> pd.Series:
    """Ext7: optimal brake u ≈ E/(E+θ) as unit attenuator (OOS only)."""
    u = (e_t / (e_t + theta + 1e-9)).clip(0.0, 1.0)
    scale = 1.0 - 0.35 * u
    scale = scale.where(e_t.index >= test_ts, 1.0)
    return scale.rename("ext7_brake_scale")


def caputo_l1_smooth_series(s: pd.Series, q: float = 0.7, h: float = 1.0, max_lag: int = 96) -> pd.Series:
    """Ext2: L1 Caputo smoothing on a unit overlay (short memory kernel)."""
    x = s.fillna(0.0).values.astype(float)
    n = len(x)
    out = np.zeros(n)
    b = np.array([(j + 1) ** (1 - q) - j ** (1 - q) for j in range(max_lag)])
    b = b / (b.sum() + 1e-12)
    for t in range(n):
        lag = min(t + 1, max_lag)
        out[t] = np.dot(b[:lag][::-1], x[t - lag + 1:t + 1])
    return pd.Series(out, index=s.index)


def apply_unit_scale(unit: pd.Series, scale: pd.Series) -> pd.Series:
    sc = scale.reindex(unit.index).fillna(1.0).values
    return pd.Series(unit.values * sc, index=unit.index)


def patch_hybrid_direction(
    inputs: dict,
    geom_dir: pd.Series,
    wstar_snap: dict,
) -> None:
    """Replace direction when signal != 0; else keep w_star."""
    for _asset, p in inputs.items():
        hours = p["hours"]
        g = geom_dir.reindex(hours, method="ffill").fillna(0.0).values
        w = wstar_snap[_asset]
        hpos = np.where(g != 0, np.sign(g).astype(int), w["hpos"])
        daily = pd.Series(hpos, index=hours).groupby(hours.normalize()).last()
        d_vals = daily.shift(1).reindex(hours, method="ffill").fillna(0.0).values
        use_geom = g != 0
        p["hpos"] = hpos.astype(int)
        p["dpos"] = np.where(use_geom, np.sign(d_vals).astype(int), w["dpos"]).astype(int)
        p["dactive"] = np.where(use_geom, np.abs(d_vals) > 0, w["dactive"]).astype(bool)


def snapshot_wstar_positions(inputs: dict) -> dict:
    snap = {}
    for asset, p in inputs.items():
        snap[asset] = {
            "hpos": np.array(p["hpos"], copy=True),
            "dpos": np.array(p["dpos"], copy=True),
            "dactive": np.array(p["dactive"], copy=True),
        }
    return snap
