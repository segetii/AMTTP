# -*- coding: utf-8 -*-
"""Shared analytics for v64 robustness / portfolio / overlay work."""
from __future__ import annotations

import numpy as np
import pandas as pd

from simulate_master_strategy import INIT, equity_metrics


def align_equity(eq: pd.Series, ref_index: pd.Index) -> pd.Series:
    return eq.reindex(ref_index).ffill().bfill()


def blend_equities(weights: dict[str, float], eq_map: dict[str, pd.Series], ref_index: pd.Index) -> pd.Series:
    out = np.zeros(len(ref_index), dtype=float)
    for name, w in weights.items():
        if w <= 0 or name not in eq_map:
            continue
        aligned = align_equity(eq_map[name], ref_index).values
        out += w * aligned
    return pd.Series(out, index=ref_index, name="blend")


def monthly_profit_table(eq: pd.Series) -> pd.DataFrame:
    m = eq.resample("ME").last()
    profit = m.diff()
    ret = m.pct_change()
    rows = []
    for i in range(1, len(m)):
        rows.append(dict(
            month=str(m.index[i].date())[:7],
            start_eq=float(m.iloc[i - 1]),
            end_eq=float(m.iloc[i]),
            profit=float(profit.iloc[i]),
            return_pct=float(ret.iloc[i]) if pd.notna(ret.iloc[i]) else 0.0,
        ))
    return pd.DataFrame(rows)


def recompound_excluding_months(monthly_df: pd.DataFrame, exclude_months: set[str]) -> pd.Series:
    eq_val = float(INIT)
    idx, vals = [], []
    for row in monthly_df.itertuples():
        if row.month not in exclude_months:
            eq_val *= 1.0 + float(row.return_pct)
        idx.append(pd.Timestamp(row.month + "-01") + pd.offsets.MonthEnd(0))
        vals.append(eq_val)
    return pd.Series(vals, index=idx)


def leave_best_n_months_out(eq: pd.Series, n: int) -> tuple[float, list[str]]:
    mdf = monthly_profit_table(eq)
    if mdf.empty:
        return float(eq.iloc[-1]), []
    top = mdf.nlargest(n, "profit")
    exclude = set(top["month"].tolist())
    syn = recompound_excluding_months(mdf, exclude)
    return float(syn.iloc[-1]), sorted(exclude)


def pct_profit_from_top_months(eq: pd.Series, n: int = 1) -> float:
    mdf = monthly_profit_table(eq)
    total = float(eq.iloc[-1] - INIT)
    if total <= 0 or mdf.empty:
        return float("nan")
    top_profit = float(mdf.nlargest(n, "profit")["profit"].sum())
    return top_profit / total


def median_monthly_return(eq: pd.Series) -> float:
    mdf = monthly_profit_table(eq)
    if mdf.empty:
        return float("nan")
    return float(mdf["return_pct"].median())


def positive_month_frac(eq: pd.Series, exclude_best_n: int = 0) -> float:
    mdf = monthly_profit_table(eq)
    if exclude_best_n > 0:
        top = set(mdf.nlargest(exclude_best_n, "profit")["month"])
        mdf = mdf[~mdf["month"].isin(top)]
    if mdf.empty:
        return float("nan")
    return float((mdf["return_pct"] > 0).mean())


def rolling_12m_calmar_series(eq: pd.Series) -> pd.Series:
    m = eq.resample("ME").last()
    calmars = []
    idx = []
    for i in range(12, len(m)):
        w = m.iloc[i - 12 : i + 1]
        ret = float(w.iloc[-1] / w.iloc[0] - 1.0)
        dd = (w - w.cummax()) / w.cummax()
        maxdd = float(dd.min())
        if maxdd >= -1e-9:
            cal = 0.0
        else:
            cal = ret / abs(maxdd)
        calmars.append(cal)
        idx.append(m.index[i])
    return pd.Series(calmars, index=idx)


def worst_calendar_year_return(eq: pd.Series) -> tuple[str, float]:
    y = eq.resample("YE").last()
    yr = y.pct_change().dropna()
    if yr.empty:
        return "", float("nan")
    worst_i = yr.idxmin()
    return str(worst_i.year), float(yr.min())


def apply_post_moonshot_overlay(
    eq: pd.Series,
    *,
    gain_thresh: float = 0.50,
    derisk_k: float = 0.50,
    cooldown_days: int = 90,
) -> pd.Series:
    """Scale returns down for cooldown_days after any month with return >= gain_thresh."""
    r = eq.pct_change().fillna(0.0).values
    idx = eq.index
    out = np.empty(len(eq))
    out[0] = float(eq.iloc[0])
    derisk_left = 0
    month_start = 0
    cur_ym = (idx[0].year, idx[0].month)

    for i in range(1, len(eq)):
        ym = (idx[i].year, idx[i].month)
        if ym != cur_ym:
            month_ret = out[i - 1] / max(out[month_start], 1e-12) - 1.0
            if month_ret >= gain_thresh:
                derisk_left = cooldown_days * 24
            month_start = i - 1
            cur_ym = ym
        k = derisk_k if derisk_left > 0 else 1.0
        out[i] = out[i - 1] * (1.0 + r[i] * k)
        if derisk_left > 0:
            derisk_left -= 1
    return pd.Series(out, index=idx)


def apply_trailing_cap_overlay(
    eq: pd.Series,
    *,
    trail_dd: float = 0.12,
    cap_k: float = 0.50,
) -> pd.Series:
    """Halve exposure while portfolio is > trail_dd below rolling peak."""
    r = eq.pct_change().fillna(0.0).values
    idx = eq.index
    out = np.empty(len(eq))
    out[0] = float(eq.iloc[0])
    peak = out[0]
    for i in range(1, len(eq)):
        peak = max(peak, out[i - 1])
        dd = 1.0 - out[i - 1] / max(peak, 1e-12)
        k = cap_k if dd >= trail_dd else 1.0
        out[i] = out[i - 1] * (1.0 + r[i] * k)
    return pd.Series(out, index=idx)


def robustness_bundle(eq: pd.Series, label: str) -> dict:
    eq_oos = eq
    m = equity_metrics(eq_oos, label)
    ex1, months1 = leave_best_n_months_out(eq_oos, 1)
    ex3, months3 = leave_best_n_months_out(eq_oos, 3)
    ex6, months6 = leave_best_n_months_out(eq_oos, 6)
    r12 = rolling_12m_calmar_series(eq_oos)
    worst_y, worst_ret = worst_calendar_year_return(eq_oos)
    mdf = monthly_profit_table(eq_oos)
    top_month = mdf.loc[mdf["profit"].idxmax()].to_dict() if not mdf.empty else {}
    return {
        "id": label,
        **m,
        "ex_best_1_final": ex1,
        "ex_best_1_months": months1,
        "ex_best_3_final": ex3,
        "ex_best_3_months": months3,
        "ex_best_6_final": ex6,
        "ex_best_6_months": months6,
        "pct_profit_top1_month": pct_profit_from_top_months(eq_oos, 1),
        "pct_profit_top3_months": pct_profit_from_top_months(eq_oos, 3),
        "median_monthly_return": median_monthly_return(eq_oos),
        "positive_month_frac": positive_month_frac(eq_oos),
        "positive_month_frac_ex_best1": positive_month_frac(eq_oos, 1),
        "median_rolling_12m_calmar": float(r12.median()) if len(r12) else float("nan"),
        "worst_calendar_year": worst_y,
        "worst_year_return": worst_ret,
        "top_month": top_month,
        "monthly_attribution": mdf.to_dict(orient="records"),
    }


# Promotion gates (INIT=$1K scale)
GATE_EX_BEST1_MIN = 50_000.0
GATE_EX_BEST3_MIN = 30_000.0
GATE_TOP1_PCT_MAX = 0.50
GATE_MEDIAN_R12_CALMAR_MIN = 2.0
GATE_WORST_YEAR_MIN = -0.35


def passes_robustness_gates(row: dict) -> dict:
    checks = {
        "ex_best_1_ok": row.get("ex_best_1_final", 0) >= GATE_EX_BEST1_MIN,
        "ex_best_3_ok": row.get("ex_best_3_final", 0) >= GATE_EX_BEST3_MIN,
        "top1_concentration_ok": row.get("pct_profit_top1_month", 1) <= GATE_TOP1_PCT_MAX,
        "rolling_calmar_ok": row.get("median_rolling_12m_calmar", 0) >= GATE_MEDIAN_R12_CALMAR_MIN,
        "worst_year_ok": row.get("worst_year_return", -1) >= GATE_WORST_YEAR_MIN,
    }
    checks["passes_all"] = all(checks.values())
    return checks
