# AMOC CGS / CBG — code package

Canonical Geometric System applied to RAPID 26°N AMOC data (2004–2024).
All analysis is strictly walk-forward (no look-ahead): the metric, mean,
standard deviation, and memory coordinate use only trailing data, and all
thresholds are calibration-only.

## code/

- **amoc_rolling_ricci.py** — the validated metric pipeline (base layer).
  Rolling Fisher-target metric G(t) over a trailing 2-yr window, online Ricci
  relaxation, nonlinear per-eigenvalue (Donoho–Gavish–Johnstone) shrinkage,
  condition-number cap. 12-month warm-up exclusion; 8 physical channels
  (moc_mar_hc10 excluded as derived/collinear). Other scripts build on this.

- **amoc_precursor_Pt.py** — instantaneous diagnostics + predictive test.
  MFLS (proved leading indicator), B (worst-case adversarial driver), ρ_eff
  (effective decay rate), and the three-phase precursor P(t). Walk-forward
  hit/false-alarm/lead over 49 low-MOC events. THE DEPLOYABLE RESULT
  (B: 100% hit / 6.9% FA at 180-day horizon; MFLS peaks on 2009-12-21 trough).

- **gmam_solver.py** — geometric Minimum Action Method (Freidlin–Wentzell
  geometric action). Analytic-gradient descent, Richardson extrapolation, and
  metric-PRECONDITIONED descent for stiff landscapes. Validated exact on the
  2-D double well (uphill = 2×barrier, downhill = 0).

- **amoc_cbg_predict.py** — CBG branch prediction (development script).
  Memory-augmented state, Controlled Future Bundle via Γ-sweep, empirical
  branch discovery, memory ablation. Builds the realized-branch target and the
  gMAM action predictor.

- **cbg_precond_run.py** — standalone preconditioned-gMAM branch runner with
  checkpointing (resumable). Produces the final certified result:
  branch accuracy 0.663 (baseline 0.638), 97.8% certified, certificate lift
  +0.42 (errors concentrate in abstention — Theorem A working as designed).
  Loads cbg_cache.pkl (regenerate from amoc_rolling_ricci.py if absent).

- **amoc_ode_walkforward.py** — walk-forward integration of the locked
  first-order canonical ODE (stabilizer; confirms passive-leads/active-suppresses).

## data/
- **rapid_amoc_clean.csv** — 14,579 half-daily records, 8 physical channels
  + derived moc index.

## results/
- **amoc_precursor_Pt_results.csv** — per-step E, MFLS, B, ρ_eff, phases, P(t).
- **amoc_cbg_results.csv** — CBG branch/flexibility per walk-forward step.
- **amoc_rolling_ricci_results.csv** — passive energy trajectory.
- **cbg_precond_ckpt.pkl** — preconditioned-gMAM branch predictions (checkpoint).

## Key findings (all walk-forward)
1. Instantaneous diagnostics (MFLS/B/ρ_eff): genuine multi-month early warning.
2. Three-phase precursor θ̈ phase: no crisis selectivity (honest negative).
3. CBG: memory carries branch info (Thm 9 directionally replicates); certified
   monitor works (lift +0.42); observed AMOC has shallow branch structure, not
   near a certifiable bifurcation.
