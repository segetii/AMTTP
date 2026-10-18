"""
Rolling Fisher target + online Ricci-flow relaxation on real AMOC data --
the SAME construction that produced the validated GSIB early-warning result
(gsib rolling_ricci_ews.py), applied here for the first time to AMOC.

Key difference from the fixed-calibration MasterOperator attempts: G(t) and
mu(t) both continuously roll forward over a trailing window, rather than
being frozen once at calibration. This is NOT the same failure mode as the
earlier hadaptive/ext7 "boiling frog" problem -- there, a THRESHOLD adapted
fast enough to absorb a slow decline before it ever fired. Here, the window
is long relative to the ~2-month acute crisis window (1 year trailing vs a
crisis that develops over ~2-3 months), so the rolling mean cannot "catch
up" fast enough to fully cancel a genuine fast-developing excursion -- this
is exactly the mechanism that worked for GSIB's 2023-Q1 buildup.

Uses the same 8 physical channels (moc_mar_hc10 excluded, kept as a
post-hoc score only, per the earlier correction), same 3-month low-pass
data preparation, same warm-up exclusion.
"""
import numpy as np, pandas as pd
from sklearn.covariance import LedoitWolf

df = pd.read_csv("/home/claude/rapid_amoc_clean.csv", parse_dates=["date"]).dropna().reset_index(drop=True)
STATE_COLS = ["t_therm10", "t_aiw10", "t_ud10", "t_ld10", "t_bw10",
              "t_gs10", "t_ek10", "t_umo10"]
SCORE_COL = "moc_mar_hc10"
Xt_raw = df[STATE_COLS].to_numpy(dtype=float)
moc_index_raw = df[SCORE_COL].to_numpy(dtype=float)
dates_raw = df["date"]
T_raw, d = Xt_raw.shape

# ---- NO smoothing. Use raw data directly (only normalisation is applied,
# below, via correlation-rescaling in the metric and std-standardization of
# the state). Low-pass filtering was never requested and its heavy per-step
# averaging destroyed the step-level dynamics signal needed downstream.
Xt = Xt_raw
moc_index = moc_index_raw
dates = dates_raw.reset_index(drop=True)
T = Xt.shape[0]
print(f"Raw data (no smoothing): T={T} steps ({dates.iloc[0].date()} to {dates.iloc[-1].date()})")

# ---- data preparation: exclude instrument warm-up (established fix) ------
deploy_start = dates_raw.iloc[0]
warmup_end = deploy_start + pd.Timedelta(days=365)
warmup_skip = int((dates >= warmup_end).values.argmax())
print(f"Excluding warm-up: {dates.iloc[0].date()} to {dates.iloc[warmup_skip-1].date()} ({warmup_skip} steps)")

# ---- rolling Fisher target + online Ricci-flow relaxation ----------------
# WINDOW chosen so it's LONG relative to the ~2-3 month acute crisis window
# (the mean/covariance can't "catch up" fast enough to cancel a genuine
# fast excursion), matching the same design principle validated on GSIB
# (12-quarter/3-year window vs a crisis unfolding over ~1 year there).
WINDOW = 365 * 2   # 2 years
SIGMA_REL = 0.3    # SAME relaxation rate validated on GSIB

def _spd_eigh(M):
    vals, vecs = np.linalg.eigh((M + M.T) / 2.0)
    vals = np.clip(vals, 1e-12, None)
    return vals, vecs


def _log_euclidean_shrink_to_identity(Sigma, eta):
    """Ricci-style smoothing on SPD cone: log-Euclidean shrink toward I.
    Real code from run_crypto_godmode_v30_fractional_ricci.py."""
    if eta <= 0:
        return Sigma
    vals, vecs = _spd_eigh(Sigma)
    log_vals = np.log(vals)
    new_vals = np.exp((1.0 - eta) * log_vals)
    S = (vecs * new_vals) @ vecs.T
    dd = np.sqrt(np.diag(S))
    return S / np.outer(dd, dd)


def rescale_to_correlation(cov):
    dd = np.sqrt(np.diag(cov))
    return cov / np.outer(dd, dd)


def cap_condition(Sigma, cap):
    """Cap the condition number by a closed-form ridge, then renormalize to
    correlation. Real code from v30 -- this directly bounds how much any
    near-degenerate direction (like the t_therm10/t_umo10 pair) can amplify
    a quadratic form, unlike LedoitWolf's estimated (not guaranteed) shrinkage."""
    vals = np.linalg.eigvalsh(Sigma)
    lam_min = float(max(vals[0], 1e-12))
    lam_max = float(vals[-1])
    cond0 = lam_max / lam_min
    if cond0 <= cap:
        return Sigma, dict(cond_before=cond0, cond_after=cond0, lambda_added=0.0)
    lam = max(0.0, (lam_max - cap * lam_min) / (cap - 1.0))
    S = Sigma + lam * np.eye(Sigma.shape[0])
    dd = np.sqrt(np.diag(S))
    S = S / np.outer(dd, dd)
    vals2 = np.linalg.eigvalsh(S)
    return S, dict(cond_before=cond0, cond_after=float(vals2[-1] / max(vals2[0], 1e-12)), lambda_added=float(lam))


def fractional_covariance(X, alpha):
    """Long-memory covariance with power-law weights (most recent = 0 age).
    Real code from v30, adapted to a rolling window slice. Also returns the
    per-channel std used in the correlation rescale, so deviations can be
    standardized consistently -- otherwise raw-unit deviations combined with
    a correlation-scale (unit-variance) G would be dimensionally mismatched."""
    X = np.nan_to_num(np.asarray(X, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(X)
    age = np.arange(n - 1, -1, -1, dtype=float)
    weights = 1.0 / np.power(age + 1.0, alpha)
    weights /= weights.sum()
    mu = np.sum(X * weights[:, None], axis=0)
    Xc = X - mu
    cov = (Xc * weights[:, None]).T @ Xc
    std = np.sqrt(np.diag(cov))
    std = np.where(std < 1e-12, 1.0, std)
    return rescale_to_correlation(cov), mu, std


KAPPA_CAP = 20.0   # numerical-stability cap, not a free/tuned parameter -
                    # this is a hard safety bound, not something to derive
                    # from data the way eta/alpha should be

# FRAC_ALPHA: equal weighting (alpha=0 -> ordinary sample covariance) is
# used as the principled null. The power-law recency-weighting in v30 was
# itself validated against a crypto-trading PnL objective, not derived from
# any statistical criterion - reusing that specific alpha value on AMOC
# data would just be a different arbitrary borrowed constant, not a fix.
# Recency-adaptation is already handled properly by SIGMA_REL's EMA
# relaxation of G(t) itself; stacking an un-derived second recency
# mechanism on top would be redundant, not principled.
FRAC_ALPHA = 0.0

from sklearn.covariance import LedoitWolf as _SKLedoitWolf


def _nonlinear_eigenvalue_shrink(Sigma_corr, n_samples):
    """Donoho-Gavish-Johnstone (2018) optimal nonlinear eigenvalue shrinkage
    under the spiked covariance model, applied to a CORRELATION matrix
    (population noise baseline = 1). Unlike linear (Ledoit-Wolf / log-
    Euclidean uniform-eta) shrinkage, each eigenvalue is shrunk by an
    amount that depends on its OWN detectability against the Marchenko-
    Pastur noise bulk -- genuine signal directions are shrunk very little,
    noise-dominated directions are shrunk hard toward 1. This is the
    correct nonlinear variant, not an approximation of it.

    aspect ratio c = d/n. BBP threshold for a detectable spike: (1+sqrt(c))^2.
    Population eigenvalue estimate (inverse MP map):
        ell = ((lam - c - 1) + sqrt((lam-c-1)^2 - 4c)) / 2
    Optimal Frobenius-loss shrinker (cos^2/sin^2 blend toward baseline 1):
        cos2 = (1 - c/(ell-1)^2) / (1 + c/(ell-1))
        shrunk = ell*cos2 + 1*(1-cos2)
    """
    d = Sigma_corr.shape[0]
    c_ratio = d / float(n_samples)
    vals, vecs = np.linalg.eigh((Sigma_corr + Sigma_corr.T) / 2.0)
    bbp_thresh = (1.0 + np.sqrt(c_ratio)) ** 2
    shrunk_vals = np.ones_like(vals)  # noise-bulk default: population value = 1
    for i, lam in enumerate(vals):
        if lam <= bbp_thresh + 1e-10:
            shrunk_vals[i] = 1.0  # below detectability: fully shrunk to baseline
            continue
        disc = (lam - c_ratio - 1.0) ** 2 - 4.0 * c_ratio
        if disc <= 0:
            shrunk_vals[i] = 1.0
            continue
        ell = ((lam - c_ratio - 1.0) + np.sqrt(disc)) / 2.0
        if ell <= 1.0 + 1e-8:
            shrunk_vals[i] = 1.0
            continue
        cos2 = (1.0 - c_ratio / (ell - 1.0) ** 2) / (1.0 + c_ratio / (ell - 1.0))
        cos2 = float(np.clip(cos2, 0.0, 1.0))
        shrunk_vals[i] = ell * cos2 + 1.0 * (1.0 - cos2)
    shrunk_vals = np.clip(shrunk_vals, 1e-6, None)
    S = (vecs * shrunk_vals) @ vecs.T
    dd = np.sqrt(np.diag(S))
    return S / np.outer(dd, dd)

G_roll, mu_roll, std_roll, _G = {}, {}, {}, None
start = warmup_skip
for t in range(start + WINDOW, T):
    w = Xt[t - WINDOW:t]
    Sigma_frac, mu_w, std_w = fractional_covariance(w, FRAC_ALPHA)
    Sigma_cap, _ = cap_condition(Sigma_frac, KAPPA_CAP)
    Sigma_flow = _nonlinear_eigenvalue_shrink(Sigma_cap, n_samples=WINDOW)
    I_S_target = np.linalg.inv(Sigma_flow)
    _G = I_S_target.copy() if _G is None else _G + SIGMA_REL * (I_S_target - _G)
    G_roll[t] = _G.copy()
    mu_roll[t] = mu_w
    std_roll[t] = std_w

t0 = start + WINDOW
print(f"Rolling metric starts at {dates.iloc[t0].date()}, WINDOW={WINDOW} steps (~2yr), sigma_rel={SIGMA_REL}")

E_online = np.full(T, np.nan)
for t in range(t0, T):
    S = (Xt[t] - mu_roll[t]) / std_roll[t]
    GS = G_roll[t] @ S
    E_online[t] = float(S @ GS)

res = pd.DataFrame({"date": dates, "E": E_online, "moc_index": moc_index}).set_index("date")
res.to_csv("/home/claude/amoc_rolling_ricci_results.csv")

print(f"\nE range: [{np.nanmin(E_online):.3f}, {np.nanmax(E_online):.3f}]")
print(f"\nTop 10 highest-E dates across the full series:")
print(res["E"].nlargest(10).to_string())

print(f"\n2008-2010 window (actual near-collapse, min MOC -4.35 Sv ~Dec 21 2009):")
print(res.loc["2009-08-01":"2010-04-30"].iloc[::10].to_string())

print(f"\nSept 2012 check (calm, MOC 13-20 Sv -- should NOT be extreme):")
print(res.loc["2012-08-01":"2012-10-01"].iloc[::10].to_string())
