# -*- coding: utf-8 -*-
"""Engine B builders — v36 PnL book + geometry godmode futures execution."""
from __future__ import annotations

import numpy as np
import pandas as pd

import run_crypto_godmode_v28_canonical_stability as v28
import v62_dual_engine_blend as v62b
from cgs_extensions import patch_hybrid_direction, snapshot_wstar_positions
from run_crypto_godmode_v35_top5_cb_transition import REG_VARIANT, build_sigma, theta_from
from run_crypto_godmode_v38_ito_tightcb import fisher_weight_noise_sqrt, regularise_sigma_g7
from run_crypto_godmode_v8_multiasset_shell import ASSETS, build_asset_inputs, fetch_futures_ohlcv_symbol
from run_crypto_godmode_v9_multiasset_tune import attach_q_hot
from run_crypto_pairs_v36_intraday_bsdt import BPD
from v49_mode1_feature_search import run_ode
from v55_730k_robust_full import compute_psi_star
from v63_dual_direction_blend import (
    D_CHAMP, Q_CHAMP, build_geometry_pnl, build_move_dir_v69, equity_from_pnl_with_cb,
)

TC_BPS = 5.0
GEO_FLIP_K = 16


def apply_leverage(pnl: pd.Series, K: float, tc_bps: float = TC_BPS) -> pd.Series:
    p = pnl.fillna(0.0)
    fee = tc_bps / 1e4 / BPD * (p.abs() > 1e-12).astype(float)
    return p * K - fee


def patch_geometry_strict(inputs: dict, geom_dir: pd.Series) -> None:
    """Standalone geometry direction — flat when stack silent."""
    for _asset, p in inputs.items():
        hours = p["hours"]
        g = geom_dir.reindex(hours, method="ffill").fillna(0.0).values
        hpos = np.where(g != 0, np.sign(g).astype(int), 0)
        daily = pd.Series(hpos, index=hours).groupby(hours.normalize()).last()
        d_vals = daily.shift(1).reindex(hours, method="ffill").fillna(0.0).values
        p["hpos"] = hpos.astype(int)
        p["dpos"] = np.sign(d_vals).astype(int)
        p["dactive"] = (np.abs(d_vals) > 0)


def build_geometry_godmode_unit(
    df,
    train_mask,
    w_star,
    b_aligned,
    ch,
    ohlc_map,
    geom_dir: pd.Series,
    *,
    kappa_max=10,
    direction_mode: str = "strict",
):
    """Godmode v28 execution with 64D geometry direction (standalone Engine B)."""
    from run_crypto_canonical_v4 import build_factor_returns

    factor_R = build_factor_returns(df)
    Sigma_base, _, _sd, bdiag = build_sigma(factor_R, train_mask, df, D_CHAMP)
    if kappa_max is None:
        Sigma_g7 = Sigma_base
    else:
        Sigma_g7, _ = regularise_sigma_g7(Sigma_base, float(kappa_max))
    theta_g7 = theta_from(b_aligned, train_mask, Sigma_g7, bdiag["budget"], Q_CHAMP)

    log_ann, _ = run_ode(df, train_mask, w_star, b_aligned, Sigma_g7, theta_g7)
    sig_map = {
        a: pd.Series(w_star[:, idx], index=df.index, name=f"wstar_{a}")
        for a, _, _, idx in ASSETS
    }
    inputs_noq = build_asset_inputs(
        df, log_ann, w_star, ch, ohlc_map, signal_kind="wstar", use_quadrant=False,
    )
    inputs_q = build_asset_inputs(
        df, log_ann, w_star, ch, ohlc_map, signal_kind="wstar", use_quadrant=True,
    )
    inputs = attach_q_hot(inputs_noq, inputs_q)

    if direction_mode == "strict":
        patch_geometry_strict(inputs, geom_dir)
    elif direction_mode == "hybrid":
        snap = snapshot_wstar_positions(inputs)
        patch_hybrid_direction(inputs, geom_dir, snap)
    else:
        raise ValueError(direction_mode)

    unit = v28.run_variant_v28(REG_VARIANT, inputs, sig_map, log_ann)["unit"]
    kp_lbl = "None" if kappa_max is None else str(kappa_max)
    ps = compute_psi_star(Sigma_g7, theta_g7, b_aligned, train_mask)
    _, rank_Ix = fisher_weight_noise_sqrt(Sigma_g7)
    v62b._GEOM[kp_lbl] = dict(psi_star=ps, rank_Ix=rank_Ix)
    return unit, log_ann, kp_lbl


def build_pnl_engine_equity(
    geo_books: dict[str, pd.Series],
    variant: str = "geo_flip",
    K: float = GEO_FLIP_K,
):
    pnl_k = apply_leverage(geo_books[variant], K)
    return equity_from_pnl_with_cb(pnl_k)[0]
