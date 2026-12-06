# ACET 2027 Paper 476 — Verified Paper-Facing Summary

- **Provenance**: `REAL`
- **Seeds**: `[42, 43, 44]`
- **Eq. 6 PPV Threshold (`eps`)**: `0.001` (sensitivity run at `0.0` included)
- **Eq. 5 Monotonicity Variant (`mono_mode`)**: `consecutive_pred` (`normalize_soh=True` via `capacity / first_valid_discharge_capacity`)

## 1. Dataset Summary
- `B0005` (NASA): 168 valid discharge cycles; q0=1.8565 Ah, final=1.3251 Ah (final SOH=0.7138); flags=None
- `B0006` (NASA): 168 valid discharge cycles; q0=2.0353 Ah, final=1.1857 Ah (final SOH=0.5825); flags=None
- `B0007` (NASA): 168 valid discharge cycles; q0=1.8911 Ah, final=1.4325 Ah (final SOH=0.7575); flags=None
- `B0018` (NASA): 132 valid discharge cycles; q0=1.855 Ah, final=1.3411 Ah (final SOH=0.7229); flags=None
- `CS2_33` (CALCE): 866 valid discharge cycles; q0=1.1602 Ah, final=0.0585 Ah (final SOH=0.0504); flags=['Sharp non-monotonic capacity jump (> 0.150 Ah) at cycle transition(s) [86, 209, 216, 471, 639].']
- `CS2_34` (CALCE): 775 valid discharge cycles; q0=1.1532 Ah, final=0.516 Ah (final SOH=0.4475); flags=['Sharp non-monotonic capacity jump (> 0.150 Ah) at cycle transition(s) [90, 272, 361, 418, 450].']
- `CS2_35` (CALCE): 932 valid discharge cycles; q0=1.1385 Ah, final=0.3015 Ah (final SOH=0.2649); flags=['Sharp non-monotonic capacity jump (> 0.150 Ah) at cycle transition(s) [787, 882].']
- `CS2_36` (CALCE): 973 valid discharge cycles; q0=1.1448 Ah, final=0.1702 Ah (final SOH=0.1486); flags=['Sharp non-monotonic capacity jump (> 0.150 Ah) at cycle transition(s) [97, 255, 546].']
- `CS2_37` (CALCE): 1038 valid discharge cycles; q0=1.1349 Ah, final=0.1889 Ah (final SOH=0.1665); flags=['Sharp non-monotonic capacity jump (> 0.150 Ah) at cycle transition(s) [98, 281].']
- `CS2_38` (CALCE): 1078 valid discharge cycles; q0=1.1395 Ah, final=0.288 Ah (final SOH=0.2527); flags=['Sharp non-monotonic capacity jump (> 0.150 Ah) at cycle transition(s) [69, 88, 96, 279, 714].']
- CALCE duplicate diagnostic CSV: `results\data_checks\calce_duplicate_report.csv`

## 2. Model Comparison & 4-Configuration Ablation Tables
### Dataset-Averaged Model Comparison (Table I / Fig. 1)
| Dataset | Model | RMSE_mean | RMSE_std | MAE_mean | MAE_std | R2_mean | PPV_eps_mean | PPV_eps_std | PPV_eps0_mean | PPV_eps0_std | Plaus_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CALCE | AI-Only (LSTM) | 0.1079 | 0.0436 | 0.0836 | 0.0379 | 0.3745 | 29.08 | 8.47 | 39.62 | 4.76 | 73.49 |
| CALCE | Hybrid PINN | 0.1391 | 0.0721 | 0.1128 | 0.0637 | -0.0232 | 26.32 | 8.46 | 39.11 | 4.85 | 78.96 |
| CALCE | Physics-Only | 0.3231 | 0.1321 | 0.2971 | 0.1262 | -3.6236 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| NASA | AI-Only (LSTM) | 0.0592 | 0.0537 | 0.0531 | 0.0502 | -2.2069 | 20.11 | 9.81 | 41.64 | 14.74 | 81.18 |
| NASA | Hybrid PINN | 0.0579 | 0.0458 | 0.0513 | 0.0431 | -2.4318 | 19.18 | 10.59 | 39.91 | 17.99 | 84.82 |
| NASA | Physics-Only | 0.1579 | 0.088 | 0.1513 | 0.0842 | -44.053 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

### 4-Configuration Monotonicity & Physics Ablation (Table II)
| Formulation | Dataset | alpha | beta | Config | RMSE_mean | RMSE_std | MAE_mean | MAE_std | PPV_eps_mean | PPV_eps_std | PPV_eps0_mean | PPV_eps0_std | Cov90_mean | Cov90_std | Plaus_mean | eps | mono_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CURRENT | CALCE | 0.0 | 0.0 | a=0.0, b=0.0 | 0.135 | 0.0721 | 0.1097 | 0.0654 | 26.89 | 10.68 | 38.79 | 7.38 | 21.25 | 19.68 | 72.09 | 0.001 | consecutive_pred |
| CURRENT | CALCE | 0.0 | 0.05 | a=0.0, b=0.05 | 0.135 | 0.0721 | 0.1097 | 0.0654 | 26.89 | 10.68 | 38.79 | 7.38 | 21.25 | 19.68 | 72.09 | 0.001 | consecutive_pred |
| CURRENT | CALCE | 0.2 | 0.0 | a=0.2, b=0.0 | 0.1823 | 0.0621 | 0.1613 | 0.0575 | 27.03 | 9.18 | 38.85 | 5.62 | 14.7 | 19.38 | 74.04 | 0.001 | consecutive_pred |
| CURRENT | CALCE | 0.2 | 0.05 | a=0.2, b=0.05 | 0.1997 | 0.0757 | 0.1796 | 0.0726 | 26.9 | 9.93 | 39.17 | 6.79 | 12.71 | 19.81 | 76.08 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.0 | 0.0 | a=0.0, b=0.0 | 0.0713 | 0.0607 | 0.0644 | 0.0568 | 30.45 | 14.48 | 52.49 | 16.74 | 39.85 | 34.21 | 79.62 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.0 | 0.05 | a=0.0, b=0.05 | 0.0713 | 0.0607 | 0.0644 | 0.0568 | 30.45 | 14.48 | 52.49 | 16.74 | 39.85 | 34.21 | 79.62 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.2 | 0.0 | a=0.2, b=0.0 | 0.1445 | 0.0639 | 0.1409 | 0.0618 | 25.32 | 15.53 | 51.83 | 15.26 | 21.05 | 23.8 | 82.39 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.2 | 0.05 | a=0.2, b=0.05 | 0.15 | 0.0664 | 0.1464 | 0.0644 | 25.19 | 15.0 | 52.71 | 13.94 | 19.78 | 22.34 | 84.55 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.0 | 0.0 | a=0.0, b=0.0 | 0.1079 | 0.0436 | 0.0836 | 0.0379 | 29.08 | 8.47 | 39.62 | 4.76 | 26.26 | 24.75 | 73.49 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.0 | 0.05 | a=0.0, b=0.05 | 0.1093 | 0.0491 | 0.0849 | 0.0429 | 28.03 | 8.15 | 39.4 | 4.68 | 28.36 | 24.99 | 75.84 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.2 | 0.0 | a=0.2, b=0.0 | 0.1406 | 0.0727 | 0.1149 | 0.0646 | 26.57 | 8.8 | 39.07 | 4.64 | 21.1 | 20.26 | 78.38 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.2 | 0.05 | a=0.2, b=0.05 | 0.1391 | 0.0721 | 0.1128 | 0.0637 | 26.32 | 8.46 | 39.11 | 4.85 | 22.13 | 23.24 | 78.96 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.0 | 0.0 | a=0.0, b=0.0 | 0.0592 | 0.0537 | 0.0531 | 0.0502 | 20.11 | 9.81 | 41.64 | 14.74 | 47.01 | 37.47 | 81.18 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.0 | 0.05 | a=0.0, b=0.05 | 0.0593 | 0.0533 | 0.0532 | 0.0497 | 20.32 | 9.67 | 41.64 | 14.74 | 47.65 | 38.59 | 80.74 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.2 | 0.0 | a=0.2, b=0.0 | 0.0536 | 0.0452 | 0.0472 | 0.042 | 19.18 | 9.85 | 41.01 | 16.29 | 57.91 | 33.93 | 83.08 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.2 | 0.05 | a=0.2, b=0.05 | 0.0579 | 0.0458 | 0.0513 | 0.0431 | 19.18 | 10.59 | 39.91 | 17.99 | 49.36 | 34.21 | 84.82 | 0.001 | consecutive_pred |

## 3. Monotonicity Loss Diagnosis & Fix Summary
- Bug (a) coupled skip when `alpha=0`: `True`
- Bug (b) shuffled batch non-consecutive pair fraction (`dt != 1`): `0.996`
- Bug (c) z-scored cycle clamping (`c_scaled < 1.0`) fraction: `0.7868`
- Mean Eq. 6 PPV across seeds/datasets reported above at both `eps=0.001` (`PPV_eps_mean`) and `eps=0.0` (`PPV_eps0_mean`).

## 4. LOCO & Statistical Test Summary
```json
[
  {
    "comparison": "Hybrid PINN vs Physics-Only (seed-averaged per cell)",
    "n_cells": 10,
    "mean_diff_rmse": -0.03082,
    "paired_t_stat": -2.2151,
    "paired_t_p": 0.053992,
    "wilcoxon_stat": 8.0,
    "wilcoxon_p": 0.048828
  },
  {
    "comparison": "Hybrid PINN vs AI-Only (LSTM) (seed-averaged per cell)",
    "n_cells": 10,
    "mean_diff_rmse": 0.0004,
    "paired_t_stat": 0.0846,
    "paired_t_p": 0.934393,
    "wilcoxon_stat": 26.0,
    "wilcoxon_p": 0.921875
  }
]
```

## 5. Conformal Calibration & Drift Summary
| Calibration_Scheme | Alpha | Nominal_Coverage (%) | PICP_mean | PICP_std | MPIW_mean | MPIW_std | q_hat_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CrossCell_LOCO | 0.05 | 95.0 | 39.22 | 32.64 | 0.0807 | 0.008 | 0.0403 |
| CrossCell_LOCO | 0.1 | 90.0 | 31.0 | 30.7 | 0.0623 | 0.0043 | 0.0311 |
| PerCell_Val15 | 0.05 | 95.0 | 41.76 | 33.08 | 0.0873 | 0.043 | 0.0436 |
| PerCell_Val15 | 0.1 | 90.0 | 33.02 | 30.73 | 0.0665 | 0.0198 | 0.0332 |

### Residual Drift Summary (KS & Mann-Whitney p-values, Shift Ratio)
- Mean test/val |residual| shift ratio across cells/seeds: `6.029`
- Runs with significant chronological drift (`p < 0.05`): `25/30`

## 6. Recommended Replacement Text Snippets
- Define State-of-Health uniformly as $\mathrm{SOH}(k) = Q(k) / Q_0$, where $Q_0$ is each cell's first valid discharge capacity.
- Report Eq. 6 PPV strictly on $[0, 1]$ SOH scale sorted by discharge cycle index at $\varepsilon = 0.001$ alongside sensitivity $\varepsilon = 0.0$.
- Keep `Plausibility_Score` from `PhysicalPlausibilityEngine` explicitly separate from Eq. 6 PPV.
- Report split conformal under-coverage in late-cycle extrapolation jointly with the Kolmogorov-Smirnov residual drift statistics.

## 7. Pending Author Choices
1. Primary $\varepsilon$ in paper Eq. 6: `1e-3` (default) vs `0.0` vs other noise floor.
2. Paper Eq. 5 monotonicity term: `consecutive_pred` (`max(0, y_hat[k] - y_hat[k-1] - eps)`) vs `prev_true` (`max(0, y_hat[k] - y[k-1] - eps)`).
3. Confirm canonical SOH normalization `Q / Q_first_valid_discharge` vs manufacturer rated nominal Ah.
4. Final wording choices for Section IV statistical power limitations (`CS2_33`..`CS2_38`, `B0005`..`B0018`).
