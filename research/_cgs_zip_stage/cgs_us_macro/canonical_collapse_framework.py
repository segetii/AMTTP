"""
================================================================================
 CANONICAL COLLAPSE FRAMEWORK  (CCF v2 — frozen baseline)
 US-macro nowcast helper. Not a walk-forward forecast, not Ricci flow, not a
 proof of Gap-Closure. Numpy + pandas only.

 Default protocol (the one this field needs):
   1. Declare a calm window that does not contain the events.
   2. Freeze transforms (caller-supplied, or a calib-only correlation rule).
   3. Freeze mu, std, G* on that window.
   4. Score E_t = Z_t' G* Z_t on every quarter. No rolling-metric warm-up.
   5. Type I alarm = rho >= C* (C* = 95th percentile of fit-calm E).
   6. Score leads against EXTERNAL dates. An always-on series has no lead.

 Optional: metric="rolling" restores the old 40-quarter G(t) mix. That warm-up
 is not required for a baseline and, on a 1986-start panel, deletes the mid-90s.
 Type II (8 points in 8-D) is off unless use_type2=True.
================================================================================
"""
from __future__ import annotations
import numpy as np, pandas as pd
from dataclasses import dataclass
from typing import Optional, Sequence

KAPPA_CAP = 20.0
FRAC_ALPHA = 0.0

def _rescale_to_correlation(cov):
    dd = np.sqrt(np.diag(cov)); return cov / np.outer(dd, dd)

def cap_condition(Sigma, cap):
    vals = np.linalg.eigvalsh(Sigma)
    lam_min = float(max(vals[0], 1e-12)); lam_max = float(vals[-1])
    if lam_max / lam_min <= cap:
        return Sigma
    lam = max(0.0, (lam_max - cap * lam_min) / (cap - 1.0))
    S = Sigma + lam * np.eye(Sigma.shape[0]); dd = np.sqrt(np.diag(S))
    return S / np.outer(dd, dd)

def fractional_covariance(X, alpha):
    X = np.nan_to_num(np.asarray(X, float))
    n = len(X); age = np.arange(n - 1, -1, -1, dtype=float)
    w = 1.0 / np.power(age + 1.0, alpha); w /= w.sum()
    mu = np.sum(X * w[:, None], axis=0); Xc = X - mu
    cov = (Xc * w[:, None]).T @ Xc
    std = np.sqrt(np.diag(cov)); std = np.where(std < 1e-12, 1.0, std)
    return _rescale_to_correlation(cov), mu, std

def nonlinear_eigenvalue_shrink(Sigma_corr, n_samples):
    d = Sigma_corr.shape[0]; c = d / float(n_samples)
    vals, vecs = np.linalg.eigh((Sigma_corr + Sigma_corr.T) / 2.0)
    bbp = (1.0 + np.sqrt(c)) ** 2; out = np.ones_like(vals)
    for i, lam in enumerate(vals):
        if lam <= bbp + 1e-10:
            out[i] = 1.0; continue
        disc = (lam - c - 1.0) ** 2 - 4.0 * c
        if disc <= 0:
            out[i] = 1.0; continue
        ell = ((lam - c - 1.0) + np.sqrt(disc)) / 2.0
        if ell <= 1.0 + 1e-8:
            out[i] = 1.0; continue
        cos2 = (1.0 - c / (ell - 1.0) ** 2) / (1.0 + c / (ell - 1.0))
        cos2 = float(np.clip(cos2, 0, 1))
        out[i] = ell * cos2 + (1.0 - cos2)
    out = np.clip(out, 1e-6, None)
    S = (vecs * out) @ vecs.T; dd = np.sqrt(np.diag(S))
    return S / np.outer(dd, dd)

def _metric_target(w):
    Sig, mu, std = fractional_covariance(w, FRAC_ALPHA)
    Sig = cap_condition(Sig, KAPPA_CAP)
    Sig = nonlinear_eigenvalue_shrink(Sig, n_samples=len(w))
    return Sig, mu, std

@dataclass
class DomainSpec:
    channels: Sequence[str]
    date_col: str = "date"
    calib_start: Optional[str] = None
    calib_end: Optional[str] = None
    window: int = 40
    sigma_rel: float = 0.3
    transforms: Optional[dict] = None
    event_dates: Optional[dict] = None
    horizon: int = 4
    metric: str = "frozen"          # "frozen" | "rolling"
    use_type2: bool = False

def _yoy(x, p):
    g = np.full_like(x, np.nan, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        g[p:] = 100.0 * (x[p:] - x[:-p]) / np.where(x[:-p] == 0, np.nan, x[:-p])
    return g

def _gap_median(x, w=20):
    s = pd.Series(x)
    return (s - s.rolling(w, min_periods=w // 2).median()).to_numpy()

def _choose_transform(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 8 or float(np.std(x)) <= 0:
        return "level"
    t = np.arange(len(x), dtype=float)
    r = abs(float(np.corrcoef(x, t)[0, 1]))
    if r > 0.9:
        return "yoy_growth"
    if r > 0.5:
        return "median_gap"
    return "level"

def _apply_transform(x, kind, period):
    if kind == "yoy_growth":
        return _yoy(x, period)
    if kind == "median_gap":
        return _gap_median(x)
    if kind == "level":
        return np.asarray(x, float)
    raise KeyError(kind)

def _rule_mask(dates, spec):
    dates = pd.to_datetime(dates)
    if spec.calib_start and spec.calib_end:
        return ((dates >= spec.calib_start) & (dates <= spec.calib_end)).to_numpy()
    n = max(spec.window, max(len(dates) // 3, 8))
    mask = np.zeros(len(dates), dtype=bool)
    mask[:n] = True
    return mask

def build_state(df, spec, period=4):
    dates = pd.to_datetime(df[spec.date_col]).reset_index(drop=True)
    freeze = _rule_mask(dates, spec)
    cols, applied = {}, {}
    for c in spec.channels:
        x = df[c].to_numpy(float)
        if spec.transforms and c in spec.transforms:
            k = spec.transforms[c]
        else:
            k = _choose_transform(x[freeze])
        cols[c] = _apply_transform(x, k, period)
        applied[c] = k
    S = pd.DataFrame(cols)
    S[spec.date_col] = dates
    return S.dropna().reset_index(drop=True), applied

def _t0(spec):
    return 0 if spec.metric == "frozen" else spec.window

def build_metric(S, spec):
    if spec.metric not in ("frozen", "rolling"):
        raise ValueError("metric must be 'frozen' or 'rolling'")
    dates = pd.to_datetime(S[spec.date_col]).reset_index(drop=True)
    Xt = S[list(spec.channels)].to_numpy(float)
    T, d = Xt.shape
    if spec.calib_start and spec.calib_end:
        cal = ((dates >= spec.calib_start) & (dates <= spec.calib_end)).values
    else:
        cal = np.zeros(T, bool)
        cal[:max(spec.window, T // 3)] = True
    if int(cal.sum()) < max(8, d + 1):
        raise ValueError(
            f"fit-calm has {int(cal.sum())} rows; need at least {max(8, d + 1)}"
        )
    Sig0, mu, std = _metric_target(Xt[cal])
    G0 = np.linalg.inv(Sig0)
    t0 = _t0(spec)
    G_roll = {}
    if spec.metric == "frozen":
        for t in range(T):
            G_roll[t] = G0.copy()
    else:
        _G = G0.copy()
        for t in range(spec.window, T):
            Sig, _, _ = _metric_target(Xt[t - spec.window:t])
            _G = _G + spec.sigma_rel * (np.linalg.inv(Sig) - _G)
            G_roll[t] = _G.copy()
    A = np.abs(Sig0) - np.eye(d)
    Lap = np.diag(A.sum(1)) - A
    Zc = (Xt[cal] - mu) / std
    a_fb = 1.0 / (np.median(np.linalg.norm(Zc, axis=1)) + 1e-9)
    return dict(Xt=Xt, dates=dates, cal=cal, G_roll=G_roll, mu=mu, std=std,
                Lap=Lap, a_fb=a_fb, d=d, T=T, t0=t0, G0=G0)

def type1_panel(mc, spec):
    Xt, dates, G_roll, mu, std = mc["Xt"], mc["dates"], mc["G_roll"], mc["mu"], mc["std"]
    Lap, a_fb, T, cal, t0 = mc["Lap"], mc["a_fb"], mc["T"], mc["cal"], mc["t0"]
    cal_idx = [t for t in range(t0, T) if cal[t] and t in G_roll]
    if len(cal_idx) < 4:
        raise ValueError(
            f"Type I fit-calm is empty or too short ({len(cal_idx)}). "
            "Frozen metric scores from t=0; rolling metric needs the "
            "warm-up to end before calib_start."
        )
    Ecal = np.array([
        ((Xt[t] - mu) / std) @ G_roll[t] @ ((Xt[t] - mu) / std) for t in cal_idx
    ])
    Mcal = np.array([
        np.linalg.norm(2 * G_roll[t] @ ((Xt[t] - mu) / std)) for t in cal_idx
    ])
    THETA = float(np.median(Ecal))
    C_E = float(np.percentile(Ecal, 95))
    RHO_C = float(np.sqrt(C_E))
    M_ADV = float(np.percentile(Mcal, 95))
    rows = []; prev = None
    for t in range(t0, T):
        if t not in G_roll:
            continue
        Z = (Xt[t] - mu) / std
        G = G_roll[t]
        GZ = G @ Z
        E = float(Z @ GZ)
        gX = 2 * GZ
        MFLS = float(np.linalg.norm(gX))
        Fb = -a_fb * Z - Lap @ Z
        nF = float(np.linalg.norm(Fb))
        gamma = E / (E + THETA)
        B = float(gX @ Fb) + M_ADV * MFLS - MFLS ** 2
        Edot = (1 - gamma) * (float(gX @ Fb) - MFLS ** 2)
        rho_eff = -Edot / E if E > 1e-12 else np.nan
        half = np.log(2) / rho_eff if (rho_eff and rho_eff > 1e-9) else np.inf
        cth = np.clip(float(gX @ Fb) / (MFLS * nF + 1e-12), -1, 1)
        theta = np.arccos(cth)
        thstar = np.arccos(np.clip(MFLS / (nF + 1e-12), -1, 1))
        rho = np.sqrt(E)
        rn = rho / RHO_C
        gr = np.nan if prev is None else (rn - prev) / max(1.0 - rn, 1e-3)
        prev = rn
        rows.append(dict(
            date=dates.iloc[t], E=E, MFLS=MFLS, gamma=gamma, B=B,
            rho_eff=rho_eff, half_life=half, theta=theta, theta_star=thstar,
            collapse_angle=theta < thstar, rho=rho, rho_norm=rn,
            crossed_Cstar=rn >= 1.0, gap_rate=gr,
        ))
    return pd.DataFrame(rows).set_index("date"), dict(
        THETA=THETA, C_E=C_E, RHO_C=RHO_C, M_ADV=M_ADV, n_fit=len(cal_idx),
    )

def _beta0(points, G, eps):
    n = len(points)
    if n == 0:
        return 0
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    for i in range(n):
        di = points[i]
        for j in range(i + 1, n):
            diff = di - points[j]
            if float(diff @ G @ diff) <= eps * eps:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj
    return len({find(i) for i in range(n)})

def type2_panel(mc, spec, sub=8):
    """Optional. Eight points in eight dimensions is not a serious Betti number."""
    Xt, dates, G_roll, mu, std = mc["Xt"], mc["dates"], mc["G_roll"], mc["mu"], mc["std"]
    cal, T, t0 = mc["cal"], mc["T"], mc["t0"]
    Z = (Xt - mu) / std
    cal_idx = [t for t in range(t0, T) if cal[t] and t in G_roll]
    Gc = G_roll[cal_idx[len(cal_idx) // 2]]
    nn = []
    for i in cal_idx:
        best = np.inf
        for j in cal_idx:
            if i == j:
                continue
            df = Z[i] - Z[j]
            dd = float(df @ Gc @ df)
            if dd < best:
                best = dd
        nn.append(np.sqrt(best))
    EPS = float(np.median(nn))
    rows = []
    for t in range(t0 + sub, T):
        if t not in G_roll:
            continue
        rows.append(dict(date=dates.iloc[t], beta0=_beta0(Z[t - sub:t], G_roll[t], EPS)))
    panel = pd.DataFrame(rows).set_index("date")
    calm = panel.index.isin(pd.to_datetime(dates[[t for t in cal_idx if t >= t0 + sub]]))
    calm_b0 = panel.loc[calm, "beta0"] if calm.any() else panel["beta0"]
    base_b0 = int(np.median(calm_b0))
    drop_thr = max(2.0, 2.0 * float(np.std(calm_b0)))
    panel["beta0_drop"] = panel["beta0"] <= (base_b0 - drop_thr)
    return panel, dict(EPS=EPS, base_beta0=base_b0, beta0_drop_thr=float(drop_thr))

def decide(panel, mc, spec, t2panel=None):
    """Type I alarm is C* only. Gap-rate is diagnostic, not part of the alarm."""
    t0 = mc["t0"]
    cal_dates = mc["dates"][[t for t in range(t0, mc["T"]) if mc["cal"][t]]]
    out = panel.copy()
    out["type1_alarm"] = out["crossed_Cstar"].astype(bool)
    if t2panel is not None:
        out["type2_alarm"] = t2panel["beta0_drop"].reindex(
            out.index, fill_value=False
        ).astype(bool)
    else:
        out["type2_alarm"] = False
    out["alarm"] = out["type1_alarm"] | out["type2_alarm"]
    calm = out.index.isin(pd.to_datetime(cal_dates))
    in_sample = float(out.loc[calm, "alarm"].mean()) if calm.any() else np.nan
    return out, dict(
        in_sample_cstar_rate=in_sample,
        n_fit_panel=int(calm.sum()),
    )

def score(out, spec):
    """Lead vs external event_dates. Valid only if the alarm was off after fit-calm."""
    if not spec.event_dates:
        return None
    start = pd.Timestamp(spec.calib_end) if spec.calib_end else out.index[0]
    res = {}
    for label, date in spec.event_dates.items():
        event = pd.Timestamp(date)
        pre = out[(out.index > start) & (out.index <= event)]
        if len(pre) == 0:
            res[label] = dict(status="no_sample", first_alarm=None, lead_months=None)
            continue
        off = pre[~pre["alarm"]]
        if len(off) == 0:
            res[label] = dict(
                status="already_on",
                first_alarm=str(pre.index[0].date()),
                lead_months=None,
            )
            continue
        last_off = off.index[-1]
        ons = pre[(pre.index > last_off) & pre["alarm"]]
        if len(ons) == 0:
            res[label] = dict(
                status="miss", first_alarm=None, lead_months=None,
                share_on=float(pre["alarm"].mean()), n_off=int((~pre["alarm"]).sum()),
            )
        else:
            first = ons.index[0]
            after = pre.loc[first:event]
            res[label] = dict(
                status="valid",
                first_alarm=str(first.date()),
                lead_months=int((event - first).days // 30),
                share_on=float(after["alarm"].mean()),
                n_off=int((~after["alarm"]).sum()),
            )
    return res

def analyze(df, spec):
    S, applied = build_state(df, spec)
    mc = build_metric(S, spec)
    panel, refs = type1_panel(mc, spec)
    t2 = None
    if spec.use_type2:
        t2, t2refs = type2_panel(mc, spec)
        refs.update(t2refs)
    out, decision = decide(panel, mc, spec, t2panel=t2)
    return dict(
        state=S, transforms=applied, metric=mc, panel=out, type2=t2,
        refs=refs, decision=decision, scoring=score(out, spec),
    )


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        df = pd.read_csv(sys.argv[1])
        chans = [c for c in df.columns if c != "date"]
        spec = DomainSpec(channels=chans, date_col="date")
        R = analyze(df, spec)
        print("transforms:", R["transforms"])
        print(R["panel"][["E", "rho_norm", "crossed_Cstar", "alarm"]].tail())
