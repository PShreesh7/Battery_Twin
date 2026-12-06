# Battery Twin: Physics-Informed Neural Network Benchmarking & Digital-Twin-Style Console

> **Physics-Informed Neural Network Benchmarking Framework for Lithium-Ion Battery State-of-Health Estimation**

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104%2B-teal.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-red.svg)](https://streamlit.io/)
[![License: Proprietary](https://img.shields.io/badge/License-All_Rights_Reserved-red.svg)](LICENSE)

---

## 1. Overview & Research Scope

Lithium-Ion batteries undergo capacity fading and impedance rise under repeated charge-discharge cycles due to Solid Electrolyte Interphase (SEI) growth and active material degradation.

**Battery Twin** benchmarks three modeling paradigms:
1. **Physics-Only Baseline:** Empirical degradation equations (Power Law, Exponential, Modified Logistic).
2. **AI-Only Baseline:** Data-driven sequence model (LSTM) trained purely on MSE data loss.
3. **Hybrid PINN (Physics-Informed Neural Network):** Composite-loss LSTM combining data loss, empirical degradation residual loss, and monotonicity regularization:
   $$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{data}} + \alpha \mathcal{L}_{\text{physics}} + \beta \mathcal{L}_{\text{monotonicity}}$$

---

## 2. Data Provenance: Real Experimental Datasets

All paper-facing benchmarks and dashboard/API runs enforce [`src/data/provenance.py`](src/data/provenance.py) (`provenance = "REAL"`), recording exact file paths, byte sizes, and SHA-256 checksums in JSON manifests. Real experimental files can live in either `data/real_dataset/` (default fallback when `data/raw/` is empty) or `data/raw/`:

| Source | Supported Real Formats (`data/real_dataset/` or `data/raw/`) | Cells Covered |
|---|---|---|
| **NASA Ames PCoE** | Official `.mat` archives (`B0005.mat`–`B0018.mat`) **or** CSV archive (`meta.csv` + `discharge.csv`) | `B0005` (168 cyc), `B0006` (168 cyc), `B0007` (168 cyc), `B0018` (132 cyc) — 636 cycles total |
| **CALCE CS2** | Arbin `.xlsx` / `.xls` workbooks (`calce/<cell_id>/**/*.xlsx` or `<cell_id>.xlsx`) | `CS2_33` (866), `CS2_34` (775), `CS2_35` (932), `CS2_36` (973), `CS2_37` (1038), `CS2_38` (1078) — 5,662 cycles total |

> **Note on Legacy Synthetic CSVs:** Earlier synthetic demo CSVs (`data/synthetic_demo/`) were removed in favor of the real NASA and CALCE experimental datasets in `data/real_dataset/`. `src/data/provenance.py` blocks synthetic runs from writing to `results/paper_facing/` unless `--synthetic-debug` / `--dry-run` is explicitly passed.

---

## 3. Architecture & Project Layout

```text
Battery_Twin/
├── configs/               # Global & dataset YAML configurations (raw_dir: data/real_dataset)
├── data/
│   ├── real_dataset/      # Authentic NASA (meta.csv + discharge.csv) and CALCE (CS2_33..CS2_38/*.xlsx)
│   ├── raw/               # Alternative location for official NASA (.mat) and CALCE (.xlsx) files
│   ├── interim/           # SHA-256-verified CALCE parsed cache (data/interim/calce_cache/)
│   └── processed/         # Standardized cycle-level feature CSVs (nasa_processed.csv, calce_processed.csv)
├── src/
│   ├── data/              # Real .mat/.csv/.xlsx loaders, SHA-256 caching, provenance guard & validator
│   ├── preprocessing/     # Scalers (fitted on training split only)
│   ├── features/          # Voltage, current, temperature feature extractors
│   ├── physics/           # Governing equations, curve fitting & decoupled/legacy loss modules
│   ├── models/            # AI-LSTM and PINN-LSTM architectures
│   ├── training/          # Unified trainer with early stopping & trackers
│   ├── evaluation/        # Metrics, Eq. 6 PPV & Physical Plausibility Engine
│   ├── uncertainty/       # Monte Carlo Dropout, calibration, & split conformal prediction
│   └── inference/         # Stateless inference service for API & dashboard
├── scripts/               # Verification, training, evaluation, LOCO, ablation & paper pipeline
├── artifacts/             # Serialized model weights, scalers, and configs
├── results/
│   ├── data_checks/       # Real-data verification reports, plots & CALCE duplicate/overlap CSV
│   ├── paper_facing/      # Verified multi-seed tables, LaTeX, Figs. 1–3, SUMMARY_FOR_PAPER.md & manifest
│   ├── metrics/           # Single-seed experiment CSVs, JSONs & provenance manifests
│   ├── figures/           # EDA, benchmark, forecast, ablation & uncertainty plots
│   └── reports/           # Benchmark notes
├── api/                   # FastAPI REST service & Pydantic schemas
├── dashboard/             # Interactive Streamlit + Plotly digital-twin-style console
└── tests/                 # Pytest unit and integration test suite
```

---

## 4. Quick Start & Installation

```bash
git clone https://github.com/PShreesh7/Battery_Twin.git
cd Battery_Twin

# Option A: Conda (recommended)
conda create -n battery_twin python=3.10 -y
conda activate battery_twin
pip install -r requirements.txt

# Option B: venv
python -m venv .venv
# Windows: .\.venv\Scripts\activate
# Linux / macOS: source .venv/bin/activate
pip install -r requirements.txt
```

---

## 5. Running Experiments

With authentic NASA and CALCE files placed under `data/real_dataset/` (or `data/raw/`), run:

- **Verify Real Dataset Integrity & SHA-256 Provenance:** `python scripts/check_real_data.py`
- **Unified Paper Regeneration Pipeline (3 seeds `[42, 43, 44]`, all 10 cells, ablation, LOCO, conformal, Figs. 1–3):** `python scripts/run_paper_pipeline.py`
- **Full Standard Training & Evaluation Pipeline (updates `data/processed/`, `artifacts/`, `results/metrics/`, `results/figures/`):** `python scripts/run_all_experiments.py`
- **Individual Research Runners:**
  - `python scripts/diagnose_pinn_ablation.py` (4-config CURRENT vs FIXED ablation)
  - `python scripts/loco_experiment.py` (Leave-One-Cell-Out + paired t-test & Wilcoxon)
  - `python src/uncertainty/conformal.py` (Split conformal calibration & KS drift diagnostics)

---

## 6. Verified Real-Data Benchmark Summary

All results below were generated from authentic NASA PCoE (`B0005`, `B0006`, `B0007`, `B0018`) and CALCE CS2 (`CS2_33`–`CS2_38`) measurements (`provenance = "REAL"`, seeds `[42, 43, 44]`, Eq. 6 PPV at `eps = 1e-3` on `SOH = Q / Q_first_valid_discharge`; see [`results/paper_facing/SUMMARY_FOR_PAPER.md`](results/paper_facing/SUMMARY_FOR_PAPER.md)):

| Dataset | Model | RMSE (mean ± std) | MAE (mean ± std) | Eq. 6 PPV (`eps=1e-3`, %) | Plausibility |
|---|---|---|---|---|---|
| **NASA PCoE** | Physics-Only | `0.1579 ± 0.0880` | `0.1513 ± 0.0842` | `0.00%` | `100.0` |
| **NASA PCoE** | AI-Only (LSTM) | `0.0592 ± 0.0537` | `0.0531 ± 0.0502` | `20.11%` | `81.18` |
| **NASA PCoE** | Hybrid PINN (`a=0.2, b=0.05`) | `0.0579 ± 0.0458` | `0.0513 ± 0.0431` | `19.18%` | `84.82` |
| **CALCE CS2** | Physics-Only | `0.3231 ± 0.1321` | `0.2971 ± 0.1262` | `0.00%` | `100.0` |
| **CALCE CS2** | AI-Only (LSTM) | `0.1079 ± 0.0436` | `0.0836 ± 0.0379` | `29.08%` | `73.49` |
| **CALCE CS2** | Hybrid PINN (`a=0.2, b=0.05`) | `0.1391 ± 0.0721` | `0.1128 ± 0.0637` | `26.32%` | `78.96` |

- **Monotonicity Loss Diagnosis (`seed=42`):** Quantified coupled-skip when `alpha=0` (`True`), `99.6%` non-consecutive pairs in shuffled batches (`3482/3496`), and `78.68%` z-scored cycle clamping (`2937/3733`).
- **FIXED Ablation Highlight (NASA):** `alpha=0.2, beta=0.0` achieved `0.0536 ± 0.0452` RMSE (`Cov90 = 57.91%`, `PPV = 19.18%`) vs CURRENT `alpha=0.2, beta=0.0` (`0.1445 ± 0.0639` RMSE, `Cov90 = 21.05%`).
- **Leave-One-Cell-Out (`n=10` cells):** Hybrid PINN vs Physics-Only `mean_diff_rmse = -0.03082` (`paired t p = 0.0540`, `Wilcoxon p = 0.0488`); Hybrid PINN vs AI-Only `mean_diff_rmse = 0.0004` (`paired t p = 0.9344`).
- **Split Conformal & Drift:** Late-cycle chronological drift (`mean test/val |residual| shift ratio = 6.029`, `25/30` runs `p < 0.05`) lowers `90%` empirical PICP to `33.02%` (`PerCell_Val15`) / `31.00%` (`CrossCell_LOCO`).
- **Low-Data Efficiency (`B0005`):** At `20%` training data, Hybrid PINN reduced RMSE from `0.3877` (AI-Only) to `0.0779`.

---

## 7. Deploying the REST API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```
Interactive OpenAPI documentation is available at `http://localhost:8000/docs`.

---

## 8. Interactive Digital-Twin-Style Dashboard

Launch the Streamlit digital-twin-style analytics console:
```bash
streamlit run dashboard/app.py
```
Open `http://localhost:8501` in your browser. Note that the dashboard operates on static benchmark datasets (or synthetic demo CSVs when real files are absent) with an autoregressive/heuristic custom-input preview; it is **not** connected to a live hardware BMS telemetry stream or closed-loop state synchronization.

---

## 9. Running Automated Tests

```bash
pytest -v
```

---

## 10. License & Citations
Copyright (c) 2026 PShreesh7. All Rights Reserved. Unauthorized copying, modification, or commercial exploitation is strictly prohibited under the [Proprietary License](LICENSE).
