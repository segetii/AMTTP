"""
================================================================================
 US MACRO — FROZEN-BASELINE NOWCAST
 Revised FRED/BIS data. Not a real-time forecast.

 Fit-calm: 1993Q1–1997Q2 (after 1990–91, before LTCM).
 Metric:   frozen G* from that window. No rolling warm-up.
 Alarm:    rho >= C* only. C* = 95th percentile of fit-calm E.
 Events:   NBER peaks, not the detector's own C* dates.
 Lead:     valid only if the alarm was off after fit-calm.
 FA:       share of non-recession quarters after fit-calm that are in alarm.

 Headline state is 8 channels with pre-declared economic transforms.
 Robustness: 5 economically distinct channels (property dropped as unidentified).
================================================================================
"""
import os
import pandas as pd
from canonical_collapse_framework import DomainSpec, analyze

DATA = os.path.join(os.path.dirname(__file__), "data")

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
# Bundled panel column is named "credit"; values are a ~100 index, not CRDQ.
prop = pd.read_csv(
    os.path.join(DATA, "full_quarterly_panel.csv"), parse_dates=["observation_date"]
).set_index("observation_date")["credit"]

raw = pd.DataFrame({
    "real_gdp": gdp, "unemployment": un, "cpi": cpi, "m2": m2,
    "credit_spread": baa, "term_spread": term, "credit": crd, "property": prop,
}).dropna().reset_index()
raw = raw.rename(columns={raw.columns[0]: "date"})

# Pre-declared economic transforms. Not a full-sample correlation hunt.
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

# NBER peaks (quarter-start containing the monthly peak).
NBER_PEAKS = {
    "2001": "2001-01-01",   # March 2001
    "2007-09": "2007-10-01",  # December 2007
    "2020": "2020-01-01",   # February 2020
}

# NBER recession quarters on this QS grid (peak through trough quarter).
NBER_RECESSION = pd.to_datetime([
    "2001-01-01", "2001-04-01", "2001-07-01", "2001-10-01",
    "2007-10-01", "2008-01-01", "2008-04-01", "2008-07-01",
    "2008-10-01", "2009-01-01", "2009-04-01",
    "2020-01-01", "2020-04-01",
])

CHANNELS_8 = list(ECONOMIC)
CHANNELS_5 = ["real_gdp", "unemployment", "credit_spread", "term_spread", "credit"]

CALIB_START, CALIB_END = "1993-01-01", "1997-06-30"


def spec_for(channels):
    return DomainSpec(
        channels=channels,
        date_col="date",
        calib_start=CALIB_START,
        calib_end=CALIB_END,
        transforms={c: ECONOMIC[c] for c in channels},
        event_dates=NBER_PEAKS,
        metric="frozen",
        use_type2=False,
    )


def post_fit_fa(panel):
    post = panel[panel.index > CALIB_END]
    rec = post.index.isin(NBER_RECESSION)
    non = post.loc[~rec]
    return dict(
        n_post=int(len(post)),
        n_nonrec=int(len(non)),
        fa_nonrec=float(non["alarm"].mean()) if len(non) else float("nan"),
        share_on=float(post["alarm"].mean()) if len(post) else float("nan"),
        n_cstar_fit=int(panel.loc[CALIB_START:CALIB_END, "crossed_Cstar"].sum()),
    )


def comparator_leads(raw_df):
    """First hit inside the 8 quarters ending at the NBER peak (standard horizon)."""
    idx = pd.to_datetime(raw_df["date"])
    ts = pd.Series(raw_df["term_spread"].to_numpy(), index=idx)
    ur = pd.Series(raw_df["unemployment"].to_numpy(), index=idx)
    inv = ts < 0
    sahm = ur - ur.rolling(4, min_periods=4).min() >= 0.50
    out = {}
    for name, flag in [("term_invert", inv), ("sahm_q", sahm)]:
        out[name] = {}
        for lab, date in NBER_PEAKS.items():
            event = pd.Timestamp(date)
            win = flag.loc[:event].tail(8)
            hits = win[win]
            if len(hits) == 0:
                out[name][lab] = dict(status="miss", first=None, lead_months=None)
            else:
                first = hits.index[0]
                out[name][lab] = dict(
                    status="hit", first=str(first.date()),
                    lead_months=int((event - first).days // 30),
                )
    return out


def report(title, R):
    p = R["panel"]
    fa = post_fit_fa(p)
    print(f"\n{title}")
    print("-" * 68)
    print(f"Quarters scored: {len(p)}  ({p.index.min().date()} .. {p.index.max().date()})")
    print(f"Fit-calm: {CALIB_START} .. {CALIB_END}  n={R['refs']['n_fit']}")
    print("Transforms (pre-declared):")
    for c, k in R["transforms"].items():
        print(f"    {c:16s} -> {k}")
    print(f"C* radius = {R['refs']['RHO_C']:.2f}   (95th pct of fit-calm E; "
          f"in-sample C* rate = {R['decision']['in_sample_cstar_rate']*100:.1f}%)")
    fit_hits = list(p.loc[CALIB_START:CALIB_END].index[p.loc[CALIB_START:CALIB_END, "crossed_Cstar"]])
    if fit_hits:
        print("  C* inside fit-calm (expected ~5% of a short sample): "
              + ", ".join(d.strftime("%Y-%m-%d") for d in fit_hits))
    print(f"After fit-calm: {fa['share_on']*100:.1f}% of quarters on  |  "
          f"false-alarm on non-recession quarters = {fa['fa_nonrec']*100:.1f}% "
          f"(n={fa['n_nonrec']})")
    print("Leads vs NBER peaks (valid only if alarm was off after fit-calm):")
    for lab, s in R["scoring"].items():
        extra = ""
        if s.get("share_on") is not None:
            extra = f"  on_after_first={s['share_on']*100:.0f}%  off_after_first={s['n_off']}"
        print(f"    {lab:8s}  status={s['status']:11s}  first={s['first_alarm']}  "
              f"lead_months={s['lead_months']}{extra}")
        ev = pd.Timestamp(NBER_PEAKS[lab])
        w = p.loc[:ev].tail(8)
        print(f"             8q to peak: on {int(w.alarm.sum())}/{len(w)}")
    print("Severity in a +/- window around each NBER peak:")
    for lab, d in NBER_PEAKS.items():
        d = pd.Timestamp(d)
        w = p.loc[d - pd.Timedelta(days=550): d + pd.Timedelta(days=200)]
        print(f"    {lab:8s}  peak E={w.E.max():.1f}  peak rho/C*={w.rho_norm.max():.2f}  "
              f"quarters on={int(w.alarm.sum())}/{len(w)}")


print("=" * 68)
print("US MACRO FROZEN-BASELINE NOWCAST")
print("=" * 68)
print("Fit-calm 1993Q1-1997Q2. Frozen G*. NBER peaks. Type II off.")
print("Revised data. Not expanding walk-forward. Not Ricci flow.")

R8 = analyze(raw, spec_for(CHANNELS_8))
report("HEADLINE — 8 channels (same series as the original pack)", R8)

R5 = analyze(raw, spec_for(CHANNELS_5))
report("ROBUSTNESS — 5 channels (drop CPI, M2, unidentified property)", R5)

print("\nCOMPARATORS (first hit in the 8 quarters ending at the NBER peak)")
print("-" * 68)
comp = comparator_leads(raw)
for name, rows in comp.items():
    print(f"  {name}:")
    for lab, s in rows.items():
        print(f"    {lab:8s}  status={s['status']:11s}  first={s['first']}  "
              f"lead_months={s['lead_months']}")

out8 = os.path.join(os.path.dirname(__file__), "results_panel.csv")
R8["panel"].to_csv(out8)
out5 = os.path.join(os.path.dirname(__file__), "results_panel_5ch.csv")
R5["panel"].to_csv(out5)
print(f"\nWrote {out8}")
print(f"Wrote {out5}")
print("Done. If the series is already on, that is the result — do not retune C*.")
