# SYNTHETIC_DEBUG_ONLY — DO NOT USE IN PAPER

- **Provenance**: `SYNTHETIC`
- **Seeds**: `[42, 43]`
- **Eq. 6 PPV Threshold (`eps`)**: `0.001` (sensitivity run at `0.0` included)
- **Eq. 5 Monotonicity Variant (`mono_mode`)**: `consecutive_pred` (`normalize_soh=True` via `capacity / first_valid_discharge_capacity`)

## 1. Dataset Summary
- `B0005` (NASA): 168 valid discharge cycles; q0=1.8501 Ah, final=1.3344 Ah (final SOH=0.7188); flags=None
- `B0006` (NASA): 168 valid discharge cycles; q0=2.0229 Ah, final=1.1681 Ah (final SOH=0.5739); flags=None
- `CS2_35` (CALCE): 650 valid discharge cycles; q0=1.1162 Ah, final=0.4607 Ah (final SOH=0.4143); flags=None
- `CS2_36` (CALCE): 650 valid discharge cycles; q0=1.0871 Ah, final=0.4105 Ah (final SOH=0.3783); flags=None
- CALCE duplicate diagnostic CSV: `None`

## 2. Model Comparison & 4-Configuration Ablation Tables
### Dataset-Averaged Model Comparison (Table I / Fig. 1)
| Dataset | Model | RMSE_mean | RMSE_std | MAE_mean | MAE_std | R2_mean | PPV_eps_mean | PPV_eps_std | PPV_eps0_mean | PPV_eps0_std | Plaus_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CALCE | AI-Only (LSTM) | 0.3978 | 0.0279 | 0.3804 | 0.0278 | -20.7154 | 45.73 | 0.8 | 59.34 | 2.65 | 79.42 |
| CALCE | Hybrid PINN | 0.3865 | 0.0249 | 0.3688 | 0.0247 | -19.4852 | 44.62 | 1.51 | 59.81 | 3.45 | 80.7 |
| CALCE | Physics-Only | 0.1536 | 0.0013 | 0.1416 | 0.0011 | -2.2178 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |
| NASA | AI-Only (LSTM) | 1.0901 | 0.0928 | 1.0894 | 0.0931 | -982.8752 | 4.6 | 3.94 | 46.71 | 9.21 | 100.0 |
| NASA | Hybrid PINN | 1.0901 | 0.0928 | 1.0894 | 0.0931 | -982.8705 | 4.6 | 3.94 | 46.71 | 9.21 | 100.0 |
| NASA | Physics-Only | 0.0068 | 0.0005 | 0.0056 | 0.0006 | 0.9657 | 0.0 | 0.0 | 0.0 | 0.0 | 100.0 |

### 4-Configuration Monotonicity & Physics Ablation (Table II)
| Formulation | Dataset | alpha | beta | Config | RMSE_mean | RMSE_std | MAE_mean | MAE_std | PPV_eps_mean | PPV_eps_std | PPV_eps0_mean | PPV_eps0_std | Cov90_mean | Cov90_std | Plaus_mean | eps | mono_mode |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CURRENT | CALCE | 0.0 | 0.0 | a=0.0, b=0.0 | 0.4284 | 0.0797 | 0.4141 | 0.0789 | 45.25 | 4.15 | 56.33 | 6.39 | 0.0 | 0.0 | 75.62 | 0.001 | consecutive_pred |
| CURRENT | CALCE | 0.0 | 0.05 | a=0.0, b=0.05 | 0.4284 | 0.0797 | 0.4141 | 0.0789 | 45.25 | 4.15 | 56.33 | 6.39 | 0.0 | 0.0 | 75.62 | 0.001 | consecutive_pred |
| CURRENT | CALCE | 0.2 | 0.0 | a=0.2, b=0.0 | 0.4882 | 0.0802 | 0.4755 | 0.0793 | 46.2 | 4.03 | 56.17 | 6.82 | 0.0 | 0.0 | 74.38 | 0.001 | consecutive_pred |
| CURRENT | CALCE | 0.2 | 0.05 | a=0.2, b=0.05 | 0.4875 | 0.0797 | 0.475 | 0.0788 | 46.36 | 4.21 | 56.64 | 6.59 | 0.0 | 0.0 | 75.0 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.0 | 0.0 | a=0.0, b=0.0 | 1.0322 | 0.0882 | 1.0314 | 0.0886 | 1.97 | 3.94 | 56.58 | 3.4 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.0 | 0.05 | a=0.0, b=0.05 | 1.0322 | 0.0882 | 1.0314 | 0.0886 | 1.97 | 3.94 | 56.58 | 3.4 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.2 | 0.0 | a=0.2, b=0.0 | 1.028 | 0.0886 | 1.0272 | 0.089 | 1.97 | 3.94 | 57.24 | 3.31 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| CURRENT | NASA | 0.2 | 0.05 | a=0.2, b=0.05 | 1.028 | 0.0886 | 1.0271 | 0.089 | 1.97 | 3.94 | 57.24 | 3.31 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.0 | 0.0 | a=0.0, b=0.0 | 0.3978 | 0.0279 | 0.3804 | 0.0278 | 45.73 | 0.8 | 59.34 | 2.65 | 0.0 | 0.0 | 79.42 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.0 | 0.05 | a=0.0, b=0.05 | 0.3975 | 0.0279 | 0.3802 | 0.0278 | 45.57 | 0.9 | 59.18 | 2.66 | 0.0 | 0.0 | 79.42 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.2 | 0.0 | a=0.2, b=0.0 | 0.3866 | 0.0248 | 0.3689 | 0.0245 | 44.46 | 1.3 | 59.81 | 3.45 | 0.0 | 0.0 | 80.7 | 0.001 | consecutive_pred |
| FIXED | CALCE | 0.2 | 0.05 | a=0.2, b=0.05 | 0.3865 | 0.0249 | 0.3688 | 0.0247 | 44.62 | 1.51 | 59.81 | 3.45 | 0.0 | 0.0 | 80.7 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.0 | 0.0 | a=0.0, b=0.0 | 1.0901 | 0.0928 | 1.0894 | 0.0931 | 4.6 | 3.94 | 46.71 | 9.21 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.0 | 0.05 | a=0.0, b=0.05 | 1.0901 | 0.0928 | 1.0894 | 0.0931 | 4.6 | 3.94 | 46.71 | 9.21 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.2 | 0.0 | a=0.2, b=0.0 | 1.0901 | 0.0928 | 1.0894 | 0.0931 | 4.6 | 3.94 | 46.71 | 9.21 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |
| FIXED | NASA | 0.2 | 0.05 | a=0.2, b=0.05 | 1.0901 | 0.0928 | 1.0894 | 0.0931 | 4.6 | 3.94 | 46.71 | 9.21 | 100.0 | 0.0 | 100.0 | 0.001 | consecutive_pred |

## 3. Monotonicity Loss Diagnosis & Fix Summary
- Bug (a) coupled skip when `alpha=0`: `True`
- Bug (b) shuffled batch non-consecutive pair fraction (`dt != 1`): `0.9933`
- Bug (c) z-scored cycle clamping (`c_scaled < 1.0`) fraction: `0.7863`
- Mean Eq. 6 PPV across seeds/datasets reported above at both `eps=0.001` (`PPV_eps_mean`) and `eps=0.0` (`PPV_eps0_mean`).

## 4. LOCO & Statistical Test Summary
```json
[
  {
    "comparison": "Hybrid PINN vs Physics-Only (seed-averaged per cell)",
    "n_cells": 4,
    "mean_diff_rmse": 0.80626,
    "paired_t_stat": 3.3265,
    "paired_t_p": 0.044835,
    "wilcoxon_stat": 0.0,
    "wilcoxon_p": 0.125
  },
  {
    "comparison": "Hybrid PINN vs AI-Only (LSTM) (seed-averaged per cell)",
    "n_cells": 4,
    "mean_diff_rmse": -0.00169,
    "paired_t_stat": -1.6303,
    "paired_t_p": 0.201533,
    "wilcoxon_stat": 1.0,
    "wilcoxon_p": 0.5
  }
]
```

## 5. Conformal Calibration & Drift Summary
| Calibration_Scheme | Alpha | Nominal_Coverage (%) | PICP_mean | PICP_std | MPIW_mean | MPIW_std | q_hat_mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CrossCell_LOCO | 0.05 | 95.0 | 91.02 | 16.84 | 2.463 | 0.1155 | 1.2315 |
| CrossCell_LOCO | 0.1 | 90.0 | 78.85 | 39.38 | 2.4119 | 0.1383 | 1.206 |
| PerCell_Val15 | 0.05 | 95.0 | 50.0 | 53.45 | 1.3856 | 1.1574 | 0.6928 |
| PerCell_Val15 | 0.1 | 90.0 | 50.0 | 53.45 | 1.3782 | 1.1654 | 0.6891 |

### Residual Drift Summary (KS & Mann-Whitney p-values, Shift Ratio)
- Mean test/val |residual| shift ratio across cells/seeds: `3.383`
- Runs with significant chronological drift (`p < 0.05`): `8/8`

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
