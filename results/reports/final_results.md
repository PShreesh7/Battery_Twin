# Battery Twin: Legacy Benchmark Report (SYNTHETIC DEMO NOTICE)

> **DATA PROVENANCE WARNING:** Every metric previously recorded in this file (Tables 1–3 and Hypotheses H1–H4) was generated from **parametric synthetic CSVs** produced by the legacy `scripts/download_data.py` generator (now [`scripts/generate_synthetic_demo.py`](../../scripts/generate_synthetic_demo.py), with outputs moved to `data/synthetic_demo/`).
>
> **These numbers are NOT from real NASA PCoE `.mat` or CALCE CS2 `.xlsx` experimental measurements and MUST NOT be cited in the ACET 2027 paper.**

---

## 1. Status of Historical Metrics in This File

1. **Withdrawn Legacy Synthetic-Run Numbers:** Earlier revisions of `final_results.md` reported:
   - Long-horizon 50-cycle `B0005` RMSE: AI-Only `0.0700 Ah`, Hybrid PINN `0.0340 Ah` (whereas `results/metrics/table_forecast_horizon.csv` recorded `0.1024 Ah` and `0.0259 Ah`).
   - Low-data 20% `B0005` RMSE: AI-Only `0.1615 Ah`, Hybrid PINN `0.1133 Ah` (whereas `results/metrics/table_low_data.csv` recorded `0.1694 Ah` and `0.0364 Ah`).
   - Physics-weight ablation on `B0005`: $\lambda=0.0 \to 0.1012$ RMSE / `5` violations (whereas `results/metrics/table_ablation.csv` recorded `0.0710` RMSE / `0` violations).
   - MC Dropout 90% empirical coverage: `51.3%` in prose vs. `74.36%` in `results/metrics/table_uncertainty.csv`.
   All of those runs used the synthetic CSVs previously stored in `data/raw/` and have been invalidated for scientific reporting.

2. **Code-Verification Outputs (`SYNTHETIC_DEBUG_ONLY_*`):** Any ablation, LOCO, or conformal files prefixed with `SYNTHETIC_DEBUG_ONLY_` in `results/metrics/` or `results/figures/` exist solely to verify code execution until real `.mat` / `.xlsx` datasets are placed in `data/raw/`.

---

## 2. How This Report Will Be Populated

Once real NASA PCoE (`.mat`) and CALCE CS2 (`.xlsx`) datasets are supplied in `data/raw/nasa/` and `data/raw/calce/`, [`src/data/provenance.py`](../../src/data/provenance.py) will verify `provenance == "REAL"` with SHA-256 manifests and regenerate all verified metrics, figures, and this report from fixed-seed runs (`seed = 42`).
