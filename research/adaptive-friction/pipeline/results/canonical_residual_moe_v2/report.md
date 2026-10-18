# Residual MoE v2 — calibration + gate

**Verdict:** MIXED (cov improved 2/4, beat GMM CRPS 2/4)

- gate fine-tune: **kept**
- elapsed_s: 0.1

## OOS comparisons (raw vs calibrated vs GMM)

| H | target | raw CRPS | raw cov80 | cal CRPS | cal cov80 | GMM CRPS | GMM cov80 | cov closer | beat GMM |
|---|--------|----------|-----------|----------|-----------|----------|-----------|------------|----------|
| 24 | E | 27.08 | 0.838 | 27.76 | 0.816 | 25.52 | 0.885 | True | False |
| 24 | e_stress24 | 2630 | 0.955 | 3310 | 0.881 | 3537 | 0.848 | True | True |
| 72 | E | 33.31 | 0.726 | 30.49 | 0.711 | 29.12 | 0.850 | False | False |
| 72 | e_stress24 | 5593 | 0.295 | 5009 | 0.294 | 9264 | 0.900 | False | True |

## VAL calibration

```json
{
  "24": {
    "tau": 1.6,
    "bias_E": -10.0,
    "bias_S": 0.0,
    "scale_E": 0.75,
    "scale_S": 0.75,
    "val_crps_E": 74.59243636282972,
    "val_crps_S": 46954.1597311629,
    "val_cov_E": 0.79375,
    "val_cov_S": 0.80625,
    "score": 0.29065984337936007
  },
  "72": {
    "tau": 0.7,
    "bias_E": 0.0,
    "bias_S": 0.0,
    "scale_E": 1.0,
    "scale_S": 1.0,
    "val_crps_E": 87.21556874953946,
    "val_crps_S": 49751.28258692281,
    "val_cov_E": 0.79375,
    "val_cov_S": 0.79375,
    "score": 0.32108009554372385
  }
}
```

_Note: report-only regeneration from moe_v2_oos_scores.csv (no retrain)_
