# canonical_lgbm_geometry_raw_concat_v1

## Question
Does concatenating Canonical geometry latents with raw market features improve LightGBM OOS performance on risk/stress tasks vs Raw-only or Geometry-only?

## Setup
- Splits: TRAIN `2021-01-01` → OOS `2023-01-01` (same as `run_crypto_pairs_v34_full_combined`)
- Walk-forward: `MIN_TRAIN=2000`, `REFIT=2160`, `backend=lightgbm`, seed=42
- Arms: **raw** (conv rv/returns), **geometry** (Canon energetics/geometry), **concat** (raw ∪ geometry)
- Feature definitions / hyperparams matched to `canonical_downstream_lgbm_v1.py`

## Stress metrics (OOS AUC)

| Task | Raw | Geometry | Concat | Δ(Concat−Raw) |
|------|----:|---------:|-------:|--------------:|
| dd_onset_H24 | 0.6747 | 0.6030 | 0.6890 | +0.0143 |
| vol_spike_H24 | 0.7797 | 0.7634 | 0.7681 | -0.0115 |
| vol_spike_H72 | 0.8244 | 0.6144 | 0.8093 | -0.0151 |

## Verdict

**MIXED** — Geometry shows partial OOS value: Concat lifts some stress tasks and/or e_stress24 beats rv24 as a single signal, but Geometry-only LightGBM does not dominate Raw across the board.

- Direction (secondary): mean Concat AUC=0.5198 (Raw=0.5215).
- Return regression (secondary): mean Concat IC=-0.0079 (Raw=-0.0052); expect weak.

## Artifacts

- `C:\amttp\research\adaptive-friction\pipeline\results\canonical_lgbm_geometry_raw_concat_v1\report.json`
- `C:\amttp\research\adaptive-friction\pipeline\results\canonical_lgbm_geometry_raw_concat_v1\metrics.csv` / `ablation_results.csv`
- `C:\amttp\research\adaptive-friction\pipeline\results\canonical_lgbm_geometry_raw_concat_v1\comparison_table.csv`
- `C:\amttp\research\adaptive-friction\pipeline\results\canonical_lgbm_geometry_raw_concat_v1\SUMMARY.txt`

