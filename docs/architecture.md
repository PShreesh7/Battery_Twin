# Battery Twin System Architecture

## 1. High-Level Overview

**Battery Twin** is a modular Python framework for benchmarking Physics-Only, AI-Only (LSTM), and Physics-Informed Neural Network (PINN) models on Lithium-Ion battery capacity degradation, paired with a digital-twin-style offline visualization dashboard.

```text
+-----------------------------------------------------------------------------+
|                             DATA INGESTION LAYER                            |
|  +-------------------------------+     +---------------------------------+  |
|  | Real NASA PCoE (.mat)         |     | Real CALCE CS2 (.xlsx)          |  |
|  | data/raw/nasa/B0005..B0018    |     | data/raw/calce/CS2_33..CS2_38   |  |
|  +---------------+---------------+     +----------------+----------------+  |
|                  +-----------------------+--------------+                   |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Provenance Guard & SHA-256 Manifest |               |
|                       | (Refuses paper runs on synthetic)   |               |
|                       +------------------+------------------+               |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Data Validation & Quality Checks    |               |
|                       | (Missing, NaNs, Outliers, Jumps)    |               |
|                       +------------------+------------------+               |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Preprocessing & Feature Engineering |               |
|                       | (Voltage, Current, Temp Statistics) |               |
|                       +------------------+------------------+               |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Unified Dataset & Temporal Splitting|               |
|                       | (Zero Leakage, Scaler Fitted on Train)              |
|                       +------------------+------------------+               |
+------------------------------------------+----------------------------------+
                                           |
+------------------------------------------+----------------------------------+
|                             MODELING & BENCHMARK                            |
|           +------------------------------+----------------------------+     |
|           |                              |                            |     |
|  +--------v--------+           +---------v--------+         +---------v-------+
|  |  Physics-Only   |           |     AI-Only      |         |   Hybrid PINN   |
|  | Empirical Fits  |           |   LSTM Network   |         | Decoupled Loss  |
|  | (PowerLaw/Exp)  |           |  Pure Data Loss  |         | Data+Phys+Mono  |
|  +--------+--------+           +---------+--------+         +---------+-------+
|           +------------------------------+----------------------------+     |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Benchmark, LOCO & Plausibility      |               |
|                       | (RMSE, MAE, R2, Monotonicity, Jump) |               |
|                       +------------------+------------------+               |
+------------------------------------------+----------------------------------+
                                           |
+------------------------------------------+----------------------------------+
|                           DEPLOYMENT & CONSOLE                              |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Packaged Model Artifacts & Scalers  |               |
|                       +------------------+------------------+               |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | FastAPI REST Inference Engine       |               |
|                       | (SOH, Capacity, Forecast, UQ)       |               |
|                       +------------------+------------------+               |
|                                          |                                  |
|                       +------------------v------------------+               |
|                       | Digital-Twin-Style Streamlit Console|               |
|                       | (Static Datasets / Demo Fallback)   |               |
|                       +-------------------------------------+               |
+-----------------------------------------------------------------------------+
```

## 2. Component Specifications

### 2.1 Data & Provenance Layer (`src/data/`, `src/preprocessing/`, `src/features/`)
- **Real Data Loaders:** `NASADataLoader` (`src/data/nasa_loader.py`) parses official NASA Ames PCoE MATLAB `.mat` files (`scipy.io.loadmat`); `CALCEDataLoader` (`src/data/calce_loader.py`) parses CALCE CS2 Arbin `.xlsx`/`.xls` workbooks (`CS2_33`–`CS2_38`). Both output the unified cycle-level schema.
- **Synthetic Demo Loaders (Non-Paper Only):** `SyntheticNASADataLoader` and `SyntheticCALCEDataLoader` read parametric synthetic CSVs from `data/synthetic_demo/` generated by `scripts/generate_synthetic_demo.py`. These files are **not** real experimental measurements.
- **Provenance Guard:** `src/data/provenance.py` verifies whether inputs are `REAL` (`.mat`/`.xlsx` in `data/raw/`) or `SYNTHETIC`, records SHA-256 hashes and fixed RNG seeds into a JSON manifest, and refuses to generate paper-facing metrics from synthetic data unless `--synthetic-debug` is passed (which prefixes all outputs with `SYNTHETIC_DEBUG_ONLY_`).
- **Validator & Feature Extractor:** `DataQualityValidator` checks completeness, monotonic cycle indices, and physical bounds; `FeatureExtractor` computes `capacity_prev`, `capacity_delta`, `rolling_decay_rate`, `temp_rise`, and `voltage_range`.

### 2.2 Physics Engine (`src/physics/`)
- Implements closed-form empirical degradation equations (`power_law`, `exponential`, `logistic`) fitted via `scipy.optimize.curve_fit` on training splits only.
- `PINNCompositeLoss` (`src/physics/loss.py`) and `PhysicsResidualModule` (`src/physics/residual.py`) preserve the original coupled/shuffled/scaled-cycle behavior by default (`decoupled=False`) for diagnostic reproducibility, and provide the fixed formulation (`decoupled=True`, `unscale_cycles=True`, `sort_cycles=True`, `consecutive_only=True`) evaluating `L_total = L_data + alpha * L_phys + beta * L_mono`.

### 2.3 Uncertainty & Evaluation Layer (`src/uncertainty/`, `src/evaluation/`)
- **Monte Carlo Dropout (`mc_dropout.py`) & Calibration (`calibration.py`):** Evaluates stochastic dropout passes and computes PICP / MPIW.
- **Split Conformal Prediction (`conformal.py`):** Computes finite-sample conformal quantiles over `|y - y_hat|` on chronological validation splits and cross-cell LOCO pools, plus KS / Mann-Whitney residual drift diagnostics.
- **Physical Plausibility Engine (`physics_checks.py`):** Computes monotonicity violations, violation rate, negative-capacity count, jump rate, and plausibility score.

### 2.4 API & Digital-Twin-Style Dashboard (`api/`, `dashboard/`)
- FastAPI REST service (`api/main.py`) and Dual-Mode Streamlit console (`dashboard/app.py`, Overview + Engineering modes).
- **Scope Note:** The dashboard is a digital-twin-style offline research interface reading static stored datasets (falling back to `data/synthetic_demo/` for UI demonstration when real files are absent); it does not ingest a live hardware BMS stream or perform closed-loop state synchronization.
