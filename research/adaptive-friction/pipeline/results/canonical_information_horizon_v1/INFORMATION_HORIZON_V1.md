# Information Horizon Curve v1

## Architecture status

**FROZEN.** No new MoE / gate / CBG blocks. No residual-expert retune for H72 coverage.
See `ARCHITECTURE_FREEZE_V1.md` in the research scripts directory.

## Thesis

Degradation of long-horizon Canonical forecasts (stubborn H72 stress coverage ~0.47–0.49)
is interpreted as an **information / predictability limit** of P(X_{t+h} | X_t),
especially as the transition becomes time-inhomogeneous:
P(X_{t+h} | X_t, E_h) with exogenous info E_h between t and t+h.

## Predictability index

```
I(h) = 1 - CRPS_canonical(h) / CRPS_persistence(h)
```

Empirical information horizon ≈ first h **after peak skill** with I(h) ≤ 0.05.

## Estimates (best-available Canonical per H)

| Target | Information horizon | Peak | Decay |
|--------|---------------------|------|-------|
| E | > 120 (still I> 0.05 at max H; peak I(24)=0.399) | H=24 I=0.399 | smooth — max skill drop=0.203; mean|ΔI|=0.088 — gradual decay |
| e_stress24 | H≈72 (I drops ≤0.05 after peak I(24)=0.337) | H=24 I=0.337 | smooth — max skill drop=0.286; mean|ΔI|=0.269 — gradual decay |

### Homogeneous μ + train-residual bootstrap (apples-to-apples across all H)

| Target | Information horizon |
|--------|---------------------|
| E | > 120 (still I> 0.05 at max H; peak I(12)=0.281) |
| e_stress24 | H≈120 (I drops ≤0.05 after peak I(96)=0.136) |

**Joint decay (Canonical):** mostly smooth / predictability-limit shaped.
- **E:** CRPS skill vs persistence remains positive through H=120 (peak at H=24 MoE); rank IC decays toward ~0 by H=96 and negative by H=120.
- **Stress:** peak skill at H=24 (frozen MoE); I≈0 already by H=48; frozen MoE at H=72 loses to persistence (I=-0.21, cov80≈0.42). The H72 stress failure looks like an information horizon, not a missing expert architecture.

**Practical information-horizon summary:** stress ≈ **48–72 bars**; E CRPS skill longer (**>120**), but E ranking skill dies earlier (**~96–120**).

## Model used per horizon

| H | μ source | Residual / ensemble |
|---|----------|---------------------|
| 6 | frozen_stage1 | mu+boot_resid |
| 12 | frozen_stage1 | mu+boot_resid |
| 24 | frozen_stage1 | frozen_mu+MoE |
| 48 | extra_stage1_heads | mu+boot_resid |
| 72 | frozen_stage1 | frozen_mu+MoE |
| 96 | extra_stage1_heads | mu+boot_resid |
| 120 | extra_stage1_heads | mu+boot_resid |

## Caveats

- Frozen MoE residual experts exist only for H∈{24,72}. Other horizons use μ + TRAIN residual bootstrap.
- Extra Stage-1-style direct heads were trained for H∈{48,96,120} (same architecture; MoE untouched).
- Short-horizon stress is highly persistent — μ+boot can lose to persistence even when IC>0.
- Coverage at H72 stress remains low (~0.42 here) under frozen MoE; this curve treats that as a predictability limit signal, not a retune trigger.

## Endogenous vs exogenous (cautious)

Endogenous reading: finite memory in Canonical state X_t — skill I(h)→0 as h grows even with a well-specified conditional model. Exogenous reading: as h increases, relevant information E_h realized between t and t+h is missing from X_t, so the true map is closer to P(X_{t+h}|X_t,E_h). This experiment does not identify which dominates; it only measures the empirical horizon.

## Outputs

- `metrics_by_horizon.csv` — primary table
- `metrics_long.csv` — all models
- `model_per_horizon.csv` — caveats
- Plots: `coverage_vs_H.png`, `crps_vs_H.png`, `ic_vs_H.png`, `I_vs_H.png`
- Extra μ weights (missing H only): `extra_mu_weights.pt`

OUT: `C:\amttp\research\adaptive-friction\pipeline\results\canonical_information_horizon_v1`
