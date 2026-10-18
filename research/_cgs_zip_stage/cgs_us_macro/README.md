# US macro frozen-baseline nowcast

This is the honest protocol for the CGS US-macro pack. It is a **revised-data
nowcast**, not a walk-forward forecast, not Ricci flow, and not a proof of
Gap-Closure.

The original `Amo&bank.zip` fitted a rolling 40-quarter metric that only started
scoring in 1998-Q2, then called 1989–2000 “calm.” That put LTCM inside \(C^*\).
This pack does what the field actually needs: a **frozen baseline**.

## Protocol

1. Fit-calm **1993Q1–1997Q2** (after 1990–91, before LTCM).
2. Pre-declared transforms: YoY for stocks (GDP, CPI, M2, credit, property
   index); **level** for unemployment and both spreads.
3. Freeze \(\mu,\mathrm{std},G_\star\) on that window. Score
   \(E_t=Z_t^\top G_\star Z_t\) on **every** later quarter. No warm-up.
4. Alarm = \(\rho\ge C^\star\) only. \(C^\star\) is the 95th percentile of
   fit-calm \(E\). Gap-rate is diagnostic, not part of the alarm.
5. Events are **NBER peaks** (2001Q1, 2007Q4, 2020Q1), not the detector’s own
   \(C^\star\) dates.
6. A lead is valid only if the alarm was **off** after fit-calm. False-alarm
   rate is the share of **non-recession** quarters after fit-calm that are on.
7. Type II is off (8 points in 8-D is not a Betti number).

Headline: 8 channels (same series as the original pack; “property” is still
the misnamed panel `credit` column). Robustness: 5 channels (drop CPI, M2,
property).

## Run

```bash
pip install -r requirements.txt
python run_experiment.py
```

Writes `results_panel.csv` (8ch) and `results_panel_5ch.csv`.

## Result (do not retune)

A mid-90s ball does **not** describe later US data. That is the finding.

| | 8 channels | 5 channels |
|---|---|---|
| Fit-calm \(n\) | 18 | 18 |
| \(C^\star\) | 3.65 | 3.43 |
| In-sample \(C^\star\) rate | 5.6% (1993Q1) | 5.6% (1993Q1) |
| Quarters on after fit-calm | **95.6%** | **88.6%** |
| FA on non-recession quarters | **95.0%** (n=101) | **87.1%** (n=101) |

Leads vs NBER peaks are “valid” only because of brief offs. After the first
crossing the alarm stays on until the peak (`on_after_first=100%`):

| Peak | 8ch first on | lead | 8q to peak |
|---|---|---|---|
| 2001Q1 | 1997Q4 (LTCM) | 39 mo | 8/8 |
| 2007Q4 | 2005Q3 | 27 mo | 8/8 |
| 2020Q1 | 2018Q3 | 18 mo | 7/8 |

Those are not usable recession leads. Energy is outside the mid-90s ball for
almost the entire post-1997 sample. Peak \(E\) still ranks 2001 < 2008 < 2020.

### Comparators (first hit in the 8 quarters ending at the peak)

| | 2001 | 2007–09 | 2020 |
|---|---|---|---|
| Term spread \(<0\) | hit, 12 mo (2000Q1) | hit, 21 mo (2006Q1) | miss (quarterly mean never \(<0\)) |
| Quarterly Sahm analogue | miss | miss | miss |

Sahm is coincident; it should not lead the peak. The term spread beats this
geometry on 2001 and 2007 under a standard 8-quarter window.

## What this is not

- Not expanding walk-forward. \(G_\star\) is one frozen fit.
- Not real-time (revised FRED/BIS files).
- Not Ricci flow (optional `metric="rolling"` is Euclidean mixing of precision
  matrices and is not used here).
- Not \(\dot E=-(1-\gamma)\mathrm{MFLS}^2\). The stored \(\dot E\) still uses
  a synthetic \(F_b=-aZ-LZ\).
- Stage 2/3 (FEDFUNDS / \(\Phi\) / hedging) are not here. Those series are
  bundled and unused.
