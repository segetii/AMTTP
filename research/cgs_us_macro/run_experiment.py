"""
================================================================================
 US MACRO — CANONICAL ODE, THEN SCORE THE TRAJECTORY
 Revised FRED/BIS data used only to build the state, fit G* and L_N, and
 set the initial Z. The result script scores the INTEGRATED path, not the
 raw FRED snapshots.

 Fit-calm: 1993Q1–1997Q2.
 G*:       frozen on that window.
 L_N:      stabilized VAR(1) on fit-calm Z only.
 ODE:      Zdot = F_base - g_X - gamma * a * g_X
           F_base = L_N Z,  a = alpha (locked) or max(alpha,0) (Version 3).
 C*_t:     2 * lambda_max(G_t) - 1, recomputed every step.
 Start:    observed Z at the last fit-calm quarter. No snap-back to data.

 Headline plant: 5 channels (8-D VAR on 17 transitions is underdetermined).
================================================================================
"""
import os
import pandas as pd
from canonical_collapse_framework import (
    DomainSpec, build_state, build_metric, fit_L_N,
    integrate_canonical_ode, score_ode_trajectory,
)

DATA = os.path.join(os.path.dirname(__file__), "data")
HERE = os.path.dirname(__file__)

def load(code, how="mean"):
    df = pd.read_csv(os.path.join(DATA, f"{code}.csv"))
    df.columns = ["date", "val"]
    df["date"] = pd.to_datetime(df["date"])
    df["val"] = pd.to_numeric(df["val"], errors="coerce")
    return df.dropna().set_index("date")["val"].resample("QS").agg(how)

gdp = load("GDPC1")
un = load("UNRATE")
cpi = load("CPIAUCSL")
m2 = load("M2SL")
baa = load("BAA10Y")
term = load("T10Y2Y")
crd = pd.read_csv(
    os.path.join(DATA, "CRDQUSAPABIS.csv"), parse_dates=["observation_date"]
).set_index("observation_date")["CRDQUSAPABIS"]
prop = pd.read_csv(
    os.path.join(DATA, "full_quarterly_panel.csv"), parse_dates=["observation_date"]
).set_index("observation_date")["credit"]

raw = pd.DataFrame({
    "real_gdp": gdp, "unemployment": un, "cpi": cpi, "m2": m2,
    "credit_spread": baa, "term_spread": term, "credit": crd, "property": prop,
}).dropna().reset_index()
raw = raw.rename(columns={raw.columns[0]: "date"})

ECONOMIC = {
    "real_gdp": "yoy_growth",
    "unemployment": "level",
    "cpi": "yoy_growth",
    "m2": "yoy_growth",
    "credit_spread": "level",
    "term_spread": "level",
    "credit": "yoy_growth",
    "property": "yoy_growth",
}
CHANNELS_5 = ["real_gdp", "unemployment", "credit_spread", "term_spread", "credit"]
CHANNELS_8 = list(ECONOMIC)
CALIB_START, CALIB_END = "1993-01-01", "1997-06-30"


def spec_for(channels):
    return DomainSpec(
        channels=channels,
        date_col="date",
        calib_start=CALIB_START,
        calib_end=CALIB_END,
        transforms={c: ECONOMIC[c] for c in channels},
        metric="frozen",
        use_type2=False,
    )


def run_plant(title, channels, gate="signed"):
    spec = spec_for(channels)
    S, applied = build_state(raw, spec)
    mc = build_metric(S, spec)
    Z_cal = (mc["Xt"][mc["cal"]] - mc["mu"]) / mc["std"]
    L_N, linfo = fit_L_N(Z_cal)
    print(f"\n{title}")
    print("-" * 68)
    print(f"channels={len(channels)}  fit-calm n={int(mc['cal'].sum())}  "
          f"L_N transitions={linfo['n_trans']}  dim={linfo['dim']}  "
          f"underdetermined={linfo['underdetermined']}")
    print(f"L_N spectral radius={linfo['spectral_radius']:.4f}  "
          f"max_real={linfo['max_real']:.4f}")
    print("transforms:", applied)

    ctl, cmeta = integrate_canonical_ode(mc, spec, L_N, use_control=True, gate=gate)
    unc, umeta = integrate_canonical_ode(mc, spec, L_N, use_control=False, gate=gate)
    sc, su = score_ode_trajectory(ctl), score_ode_trajectory(unc)

    print(f"G* frozen. C* = 2*lam_max(G)-1 = {cmeta['C_star0']:.4f}  "
          f"(recomputed every step; constant because G is frozen)")
    print(f"THETA={cmeta['THETA']:.4f}  Euler h={cmeta['DT']:.5f}  "
          f"substeps/quarter={cmeta['n_sub']}  start Z={cmeta['t_start']}")
    print(f"diverged controlled={cmeta['diverged']}  uncontrolled={umeta['diverged']}")
    print("Controlled trajectory:")
    print(f"  n={sc['n']}  share E>=C*={sc['share_above_Cstar']*100:.1f}%  "
          f"peak E={sc['peak_E']:.4f} on {sc['peak_E_date']}  "
          f"final E={sc['final_E']:.4f}  peak gamma={sc['peak_gamma']:.4f}")
    print(f"  median alpha={sc['median_alpha']:.4f}  share alpha>0={sc['share_alpha_pos']*100:.1f}%")
    print("Uncontrolled trajectory (gamma=0):")
    print(f"  n={su['n']}  share E>=C*={su['share_above_Cstar']*100:.1f}%  "
          f"peak E={su['peak_E']:.4f} on {su['peak_E_date']}  "
          f"final E={su['final_E']:.4f}")
    tag = f"{len(channels)}ch_{gate}"
    ctl_path = os.path.join(HERE, f"ode_controlled_{tag}.csv")
    unc_path = os.path.join(HERE, f"ode_uncontrolled_{tag}.csv")
    ctl.to_csv(ctl_path)
    unc.to_csv(unc_path)
    print(f"wrote {ctl_path}")
    print(f"wrote {unc_path}")
    return ctl, unc, sc, su, linfo


print("=" * 68)
print("CANONICAL ODE ON US MACRO STATE, THEN SCORE THE PATH")
print("=" * 68)
print("Not a FRED snapshot nowcast. Not NBER leads on raw data.")
print("Locked ODE: Zdot = L_N Z - g_X - gamma * alpha * g_X")

run_plant("HEADLINE — 5 channels, locked signed alpha", CHANNELS_5, gate="signed")
run_plant("VERSION 3 GATE — 5 channels, alpha_+", CHANNELS_5, gate="plus")
run_plant("8 CHANNELS — identified only if you accept a 17 x 64 VAR", CHANNELS_8, gate="signed")
print("\nDone. Score files are the ODE trajectories, not FRED.")
