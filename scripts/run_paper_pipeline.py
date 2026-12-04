"""
End-to-End Paper Regeneration Pipeline (ACET 2027, Paper ID 476, Track 3).

Runs ONCE real NASA PCoE (.mat) and CALCE CS2 (.xlsx) files are placed in data/raw/:
  1. Verifies real data integrity, SHA-256 hashes, and CALCE duplicate diagnostics.
  2. Trains & evaluates Physics-Only, AI-Only (LSTM), and Fixed Hybrid PINN on ALL cells
     across multiple seeds (default: 42, 43, 44).
  3. Runs the 4-configuration ablation (CURRENT vs FIXED formulations) across all seeds.
  4. Runs Leave-One-Cell-Out (LOCO) cross-validation + paired t-test & Wilcoxon tests.
  5. Runs Split Conformal Prediction (alpha=0.10 and alpha=0.05) + drift diagnostics.
  6. Exports paper-facing CSVs, LaTeX tables, Figs. 1-3 (vector PDF + >=300 dpi PNG),
     figure_mapping.csv, SUMMARY_FOR_PAPER.md, and manifest.json into results/paper_facing/.

Use --dry-run ONLY to test end-to-end mechanics on data/synthetic_demo/:
  - refuses to touch results/paper_facing/
  - writes exclusively to results/SYNTHETIC_DEBUG_ONLY_dry_run/
  - prefixes EVERY output filename with SYNTHETIC_DEBUG_ONLY_
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy import stats
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.check_real_data import ALL_EXPECTED_CELLS, run_check_real_data
from scripts.diagnose_pinn_ablation import CONFIGS_4, run_phase2_and_phase3
from scripts.loco_experiment import run_loco_experiment
from src.data.provenance import load_verified_dataset_cells, write_provenance_manifest
from src.data.unified_dataset import BatterySequenceDataset, prepare_temporal_splits
from src.evaluation.metrics import compute_regression_metrics, ppv_violation_details
from src.evaluation.physics_checks import PhysicalPlausibilityEngine
from src.features.extractor import FeatureExtractor
from src.models.ai_lstm import AIBatteryLSTM
from src.models.pinn_lstm import PINNBatteryLSTM
from src.physics.baseline import PhysicsOnlyBaseline
from src.physics.fitting import select_best_physics_equation
from src.training.trainer import BatteryModelTrainer
from src.uncertainty.conformal import run_conformal_experiment
from src.utils.logger import setup_logger
from src.utils.seed import set_seed

logger = setup_logger("run_paper_pipeline")


def _discover_dry_run_cells() -> List[str]:
    """List cells actually present in data/synthetic_demo/ without fabricating CS2_33/CS2_34."""
    cells: List[str] = []
    for dname in ("nasa", "calce"):
        d = Path("data/synthetic_demo") / dname
        if d.exists():
            for p in sorted(d.glob("*.csv")):
                cells.append(p.stem)
    return cells


def _evaluate_main_models_one_seed(
    cells_map: Dict[str, Tuple[str, pd.DataFrame]],
    seed: int,
    epochs: int,
    mono_mode: str,
    eps: float,
    provenance: str,
    tmp_root: Path,
) -> pd.DataFrame:
    """Train & evaluate Physics-Only, AI-Only (LSTM), and Fixed Hybrid PINN on all cells for one seed."""
    extractor = FeatureExtractor()
    plausibility = PhysicalPlausibilityEngine()
    feature_cols = FeatureExtractor.DEFAULT_FEATURE_COLS
    seq_length = 5
    rows: List[Dict[str, Any]] = []

    for cid, (dname, df) in cells_map.items():
        df_feat = extractor.extract_features(df)
        splits = prepare_temporal_splits(df_feat, feature_cols, target_col="capacity", seq_length=seq_length)
        scaler = splits["scaler"]
        raw_tr = splits["raw_splits"][0]
        raw_te = splits["raw_splits"][2]

        q0_cell = float(df["capacity"].iloc[0])
        q0_fit = float(raw_tr["capacity"].iloc[0])
        c_mean = float(scaler.means.get("cycle", 0.0))
        c_std = float(scaler.stds.get("cycle", 1.0))

        train_loader = DataLoader(BatterySequenceDataset(*splits["train"]), batch_size=16, shuffle=False)
        val_loader = DataLoader(BatterySequenceDataset(*splits["val"]), batch_size=16, shuffle=False)
        test_loader = DataLoader(BatterySequenceDataset(*splits["test"]), batch_size=16, shuffle=False)

        y_true = raw_te["capacity"].values[seq_length - 1 :]
        test_cycles = raw_te["cycle"].values[seq_length - 1 :]
        y_true_full = raw_te["capacity"].values
        cycles_full = raw_te["cycle"].values

        # 1. Physics-Only Baseline
        set_seed(seed)
        phys = PhysicsOnlyBaseline()
        phys.fit(raw_tr["cycle"].values, raw_tr["capacity"].values, q0_initial=q0_fit)
        y_pred_phys = phys.predict(test_cycles)
        y_pred_phys_full = phys.predict(cycles_full)
        m_phys_full = compute_regression_metrics(y_true_full, y_pred_phys_full)

        # 2. AI-Only LSTM
        set_seed(seed)
        ai_model = AIBatteryLSTM(input_size=len(feature_cols), hidden_size=64, num_layers=2, dropout=0.2)
        ai_trainer = BatteryModelTrainer(
            model=ai_model,
            experiment_id=f"MAIN_{cid}_AI_s{seed}",
            output_dir=str(tmp_root / f"main_s{seed}" / f"{cid}_ai"),
            is_pinn=False,
            epochs=epochs,
            patience=25,
            seed=seed,
        )
        ai_trainer.fit(train_loader, val_loader)
        ai_model.eval()
        ai_preds = []
        with torch.no_grad():
            for X_b, _, _, _ in test_loader:
                ai_preds.extend(ai_model(X_b).squeeze(-1).numpy())
        y_pred_ai = np.array(ai_preds, dtype=np.float64)

        # 3. Hybrid PINN (Fixed formulation)
        set_seed(seed)
        best_eq, phys_params, _ = select_best_physics_equation(
            raw_tr["cycle"].values, raw_tr["capacity"].values, q0_initial=q0_fit
        )
        pinn_model = PINNBatteryLSTM(
            input_size=len(feature_cols),
            hidden_size=64,
            num_layers=2,
            dropout=0.2,
            equation_name=best_eq,
            physics_params=phys_params,
            decoupled=True,
            alpha_physics=0.2,
            beta_monotonicity=0.05,
            unscale_cycles=True,
            cycle_mean=c_mean,
            cycle_std=c_std,
            sort_cycles=True,
            consecutive_only=True,
            mono_mode=mono_mode,
            mono_eps=eps,
            normalize_soh=True,
        )
        pinn_trainer = BatteryModelTrainer(
            model=pinn_model,
            experiment_id=f"MAIN_{cid}_PINN_s{seed}",
            output_dir=str(tmp_root / f"main_s{seed}" / f"{cid}_pinn"),
            is_pinn=True,
            epochs=epochs,
            patience=25,
            seed=seed,
        )
        pinn_trainer.fit(train_loader, val_loader)
        pinn_model.eval()
        pinn_preds = []
        with torch.no_grad():
            for X_b, _, _, _ in test_loader:
                pinn_preds.extend(pinn_model(X_b).squeeze(-1).numpy())
        y_pred_pinn = np.array(pinn_preds, dtype=np.float64)

        for model_name, y_pred, extra_rmse_full in [
            ("Physics-Only", y_pred_phys, m_phys_full["rmse"]),
            ("AI-Only (LSTM)", y_pred_ai, np.nan),
            ("Hybrid PINN", y_pred_pinn, np.nan),
        ]:
            m = compute_regression_metrics(y_true, y_pred)
            ppv_e = ppv_violation_details({cid: (test_cycles, y_pred / q0_cell)}, eps=eps)
            ppv_0 = ppv_violation_details({cid: (test_cycles, y_pred / q0_cell)}, eps=0.0)
            plaus = plausibility.evaluate_plausibility(y_pred, cid)
            rows.append({
                "Dataset": dname.upper(),
                "Cell": cid,
                "Model": model_name,
                "RMSE": round(m["rmse"], 4),
                "MAE": round(m["mae"], 4),
                "R2": round(m["r2"], 4),
                "RMSE_FullWindow_PhysOnly": round(extra_rmse_full, 4) if np.isfinite(extra_rmse_full) else np.nan,
                "PPV_eps (%)": round(ppv_e["ppv_pct"], 2),
                "PPV_eps0 (%)": round(ppv_0["ppv_pct"], 2),
                "Plausibility_Score": plaus["plausibility_score"],
                "n_test_aligned": int(len(y_true)),
                "n_test_full": int(len(y_true_full)),
                "soh_q0": round(q0_cell, 6),
                "eps": eps,
                "mono_mode": mono_mode,
                "Seed": seed,
                "Provenance": provenance,
            })

    return pd.DataFrame(rows)


def _save_fig(fig: plt.Figure, fig_dir: Path, stem: str, prefix: str) -> Tuple[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = fig_dir / f"{prefix}{stem}.pdf"
    png_path = fig_dir / f"{prefix}{stem}.png"
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return str(pdf_path), str(png_path)


def _generate_paper_figures(
    ds_summary: pd.DataFrame,
    cell_summary: pd.DataFrame,
    ablation_summary: pd.DataFrame,
    conf_summary: pd.DataFrame,
    fig_dir: Path,
    prefix: str,
    eps: float,
    mono_mode: str,
) -> List[Dict[str, str]]:
    """Render Figs. 1-3 in both vector PDF and >=300 dpi PNG and return mapping rows."""
    tag = " [SYNTHETIC_DEBUG_ONLY]" if prefix else ""
    mapping: List[Dict[str, str]] = []
    model_order = ["Physics-Only", "AI-Only (LSTM)", "Hybrid PINN"]
    colors = {"Physics-Only": "#64748B", "AI-Only (LSTM)": "#D97706", "Hybrid PINN": "#087F8C"}

    # --- Fig. 1: Dataset-Averaged RMSE & Eq. 6 PPV (mean +/- std) ---
    datasets = [d for d in ["NASA", "CALCE"] if d in ds_summary["Dataset"].unique()]
    fig1, axes1 = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=300)
    x = np.arange(len(datasets))
    w = 0.25
    for ax_idx, (metric_col, err_col, ylabel, title_s) in enumerate([
        ("RMSE_mean", "RMSE_std", "Capacity RMSE (Ah)", "Test RMSE (Mean +/- SD)"),
        ("PPV_eps_mean", "PPV_eps_std", f"Eq. 6 PPV (%, eps={eps})", f"Eq. 6 PPV Rate (%, eps={eps})"),
    ]):
        ax = axes1[ax_idx]
        for i, mname in enumerate(model_order):
            sub = ds_summary[ds_summary["Model"] == mname].set_index("Dataset").reindex(datasets)
            vals = sub[metric_col].fillna(0.0).values
            errs = sub[err_col].fillna(0.0).values
            ax.bar(
                x + (i - 1) * w,
                vals,
                w,
                yerr=errs,
                capsize=3,
                label=mname,
                color=colors[mname],
                alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(f"{title_s}{tag}", fontsize=10.5)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(fontsize=8)
    fig1.tight_layout()
    pdf1, png1 = _save_fig(fig1, fig_dir, "fig1_dataset_comparison", prefix)
    mapping.append({
        "figure_id": "Fig. 1",
        "title": "Dataset-averaged RMSE and Eq. 6 PPV comparison across Physics-Only, LSTM, and Hybrid PINN",
        "pdf_path": pdf1,
        "png_path": png1,
        "source_csv": f"{prefix}dataset_comparison_summary.csv",
    })

    # --- Fig. 2: Per-Cell RMSE across all evaluated cells (mean +/- std across seeds) ---
    cell_summary["_ds_rank"] = cell_summary["Dataset"].map({"NASA": 0, "CALCE": 1}).fillna(2)
    cell_summary = cell_summary.sort_values(["_ds_rank", "Cell", "Model"]).drop(columns=["_ds_rank"])
    cells_ord = list(dict.fromkeys(cell_summary["Cell"].tolist()))
    fig2, ax2 = plt.subplots(figsize=(max(10.0, 0.95 * len(cells_ord)), 4.8), dpi=300)
    xc = np.arange(len(cells_ord))
    wc = 0.26
    max_y2 = 0.0
    for i, mname in enumerate(model_order):
        sub = cell_summary[cell_summary["Model"] == mname].set_index("Cell").reindex(cells_ord)
        vals2 = sub["RMSE_mean"].fillna(0.0).values
        errs2 = sub["RMSE_std"].fillna(0.0).values
        if len(vals2):
            max_y2 = max(max_y2, float(np.max(vals2 + errs2)))
        ax2.bar(
            xc + (i - 1) * wc,
            vals2,
            wc,
            yerr=errs2,
            capsize=2.5,
            label=mname,
            color=colors[mname],
            alpha=0.92,
        )
    if max_y2 > 0:
        ax2.set_ylim(0, max_y2 * 1.18)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(cells_ord, rotation=20, ha="right", fontsize=9.5)
    ax2.set_ylabel("Test Capacity RMSE (Ah)", fontsize=10)
    ax2.set_title(f"Per-Cell Test RMSE (Mean +/- SD Across Seeds){tag}", fontsize=11)
    ax2.grid(axis="y", linestyle=":", alpha=0.6)
    ax2.legend(fontsize=8.5, loc="upper left")
    fig2.tight_layout()
    pdf2, png2 = _save_fig(fig2, fig_dir, "fig2_per_cell_rmse", prefix)
    mapping.append({
        "figure_id": "Fig. 2",
        "title": "Per-cell test RMSE across all evaluated cells (mean +/- std over seeds)",
        "pdf_path": pdf2,
        "png_path": png2,
        "source_csv": f"{prefix}per_cell_comparison_summary.csv",
    })

    # --- Fig. 3: Ablation Eq. 6 PPV (Current vs Fixed) & Split Conformal Coverage ---
    fig3, axes3 = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
    ax3a, ax3b = axes3

    # Left panel: Fixed vs Current Eq. 6 PPV averaged over all cells per (alpha, beta)
    abl_avg = (
        ablation_summary.groupby(["Formulation", "alpha", "beta"], as_index=False)
        .agg(PPV_mean=("PPV_eps_mean", "mean"))
    )
    sub_c = abl_avg[abl_avg["Formulation"] == "CURRENT"].set_index(["alpha", "beta"]).reindex(CONFIGS_4)
    sub_f = abl_avg[abl_avg["Formulation"] == "FIXED"].set_index(["alpha", "beta"]).reindex(CONFIGS_4)
    xa = np.arange(len(CONFIGS_4))
    vc = sub_c["PPV_mean"].fillna(0.0).values
    vf = sub_f["PPV_mean"].fillna(0.0).values
    ax3a.bar(xa - 0.18, vc, 0.36, label="Current (Coupled/Shuffled)", color="#D97706")
    ax3a.bar(xa + 0.18, vf, 0.36, label=f"Fixed ({mono_mode})", color="#087F8C")
    max_3a = float(max(np.max(vc), np.max(vf), 1.0))
    ax3a.set_ylim(0, max_3a * 1.24)
    ax3a.set_xticks(xa)
    ax3a.set_xticklabels([f"({a},{b})" for a, b in CONFIGS_4], fontsize=9)
    ax3a.set_ylabel(f"Mean Eq. 6 PPV (%, eps={eps})", fontsize=9.5)
    ax3a.set_title(f"(a) Ablation Eq. 6 PPV: Current vs Fixed{tag}", fontsize=10)
    ax3a.grid(axis="y", linestyle=":", alpha=0.6)
    ax3a.legend(fontsize=8, loc="upper right")

    # Right panel: Conformal Empirical PICP Coverage at alpha=0.10 & alpha=0.05
    schemes = [s for s in ["PerCell_Val15", "CrossCell_LOCO"] if s in conf_summary["Calibration_Scheme"].unique()]
    if schemes:
        xs = np.arange(len(schemes))
        w_s = 0.32
        c90 = conf_summary[conf_summary["Alpha"] == 0.10].set_index("Calibration_Scheme").reindex(schemes)
        c95 = conf_summary[conf_summary["Alpha"] == 0.05].set_index("Calibration_Scheme").reindex(schemes)
        v90, e90 = c90["PICP_mean"].fillna(0.0).values, c90["PICP_std"].fillna(0.0).values
        v95, e95 = c95["PICP_mean"].fillna(0.0).values, c95["PICP_std"].fillna(0.0).values
        e90_clip = [np.minimum(e90, v90), np.minimum(e90, 100.0 - v90)]
        e95_clip = [np.minimum(e95, v95), np.minimum(e95, 100.0 - v95)]
        ax3b.bar(xs - w_s / 2, v90, w_s, yerr=e90_clip, capsize=3, label="90% Target (alpha=0.10)", color="#087F8C")
        ax3b.bar(xs + w_s / 2, v95, w_s, yerr=e95_clip, capsize=3, label="95% Target (alpha=0.05)", color="#1E3A8A")
        ax3b.axhline(90.0, color="#087F8C", linestyle="--", linewidth=1.2, alpha=0.8)
        ax3b.axhline(95.0, color="#1E3A8A", linestyle="--", linewidth=1.2, alpha=0.8)
        ax3b.set_xticks(xs)
        ax3b.set_xticklabels(schemes, fontsize=9)
    ax3b.set_ylim(0, 118)
    ax3b.set_ylabel("Empirical PICP Coverage (%)", fontsize=9.5)
    ax3b.set_title(f"(b) Split Conformal Coverage{tag}", fontsize=10)
    ax3b.grid(axis="y", linestyle=":", alpha=0.6)
    ax3b.legend(fontsize=8, loc="upper right")

    fig3.tight_layout()
    pdf3, png3 = _save_fig(fig3, fig_dir, "fig3_ablation_and_conformal", prefix)
    mapping.append({
        "figure_id": "Fig. 3",
        "title": "4-Config Monotonicity Ablation (Current vs Fixed Eq. 6 PPV) and Split Conformal Coverage",
        "pdf_path": pdf3,
        "png_path": png3,
        "source_csv": f"{prefix}ablation_multiseed_summary.csv; {prefix}conformal_multiseed_summary.csv",
    })
    return mapping


def _df_to_markdown_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def run_paper_pipeline(
    cells_filter: Optional[List[str]] = None,
    seeds: Optional[List[int]] = None,
    eps: float = 1e-3,
    mono_mode: str = "consecutive_pred",
    epochs: int = 100,
    loco_epochs: int = 80,
    dry_run: bool = False,
) -> Dict[str, Any]:
    seeds_list = seeds or [42, 43, 44]
    if dry_run:
        logger.warning("=================================================================")
        logger.warning("SYNTHETIC_DEBUG_ONLY DRY-RUN MODE ACTIVE!")
        logger.warning("Using data/synthetic_demo/ ONLY to verify code mechanics.")
        logger.warning("NEVER report these numbers in the paper or results/paper_facing/!")
        logger.warning("=================================================================")
        out_root = Path("results/SYNTHETIC_DEBUG_ONLY_dry_run")
        tmp_root = Path("artifacts/dry_run_tmp")
        prefix = "SYNTHETIC_DEBUG_ONLY_"
        target_cells = cells_filter or _discover_dry_run_cells()
        check_out_dir = str(out_root / "data_checks")
    else:
        out_root = Path("results/paper_facing")
        tmp_root = Path("artifacts/paper_runs_tmp")
        prefix = ""
        target_cells = cells_filter or list(ALL_EXPECTED_CELLS)
        check_out_dir = "results/data_checks"

    out_root.mkdir(parents=True, exist_ok=True)
    metrics_dir = out_root / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Step 1: Real data check
    check_report = run_check_real_data(
        cells=target_cells,
        out_dir=check_out_dir,
        synthetic_debug=dry_run,
    )
    if check_report["status"] != "PASS":
        raise RuntimeError(
            f"Data verification FAILED ({check_report['status']}). "
            f"Missing={check_report['missing_cells']}, Errors={check_report['parse_errors']}. "
            "Place verified real NASA (.mat) and CALCE (.xlsx) files under data/raw/ before running."
        )

    provenance, cells_map, file_records = load_verified_dataset_cells(
        allow_synthetic_debug=dry_run,
        cells_filter=target_cells,
        calce_duplicate_report_path=str(Path(check_out_dir) / f"{prefix}calce_duplicate_report.csv"),
    )
    if not dry_run and provenance != "REAL":
        raise RuntimeError("Provenance guard triggered: non-REAL data cannot write to results/paper_facing/.")

    # Step 2a: Main Model Comparison across seeds
    main_frames = [
        _evaluate_main_models_one_seed(
            cells_map=cells_map,
            seed=s,
            epochs=epochs,
            mono_mode=mono_mode,
            eps=eps,
            provenance=provenance,
            tmp_root=tmp_root,
        )
        for s in seeds_list
    ]
    df_main_all = pd.concat(main_frames, ignore_index=True)

    df_ds_sum = df_main_all.groupby(["Dataset", "Model"], as_index=False).agg(
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        R2_mean=("R2", "mean"),
        PPV_eps_mean=("PPV_eps (%)", "mean"),
        PPV_eps_std=("PPV_eps (%)", "std"),
        PPV_eps0_mean=("PPV_eps0 (%)", "mean"),
        PPV_eps0_std=("PPV_eps0 (%)", "std"),
        Plaus_mean=("Plausibility_Score", "mean"),
    )
    df_cell_sum = df_main_all.groupby(["Dataset", "Cell", "Model"], as_index=False).agg(
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        PPV_eps_mean=("PPV_eps (%)", "mean"),
        PPV_eps0_mean=("PPV_eps0 (%)", "mean"),
    )
    for dframe in (df_ds_sum, df_cell_sum):
        for col in dframe.columns:
            if col.startswith(("RMSE", "MAE", "R2")):
                dframe[col] = dframe[col].round(4)
            elif col.startswith(("PPV", "Plaus")):
                dframe[col] = dframe[col].round(2)

    main_all_csv = metrics_dir / f"{prefix}all_cells_comparison_per_seed.csv"
    ds_sum_csv = metrics_dir / f"{prefix}dataset_comparison_summary.csv"
    cell_sum_csv = metrics_dir / f"{prefix}per_cell_comparison_summary.csv"
    df_main_all.to_csv(main_all_csv, index=False)
    df_ds_sum.to_csv(ds_sum_csv, index=False)
    df_cell_sum.to_csv(cell_sum_csv, index=False)

    # Step 2b: 4-Config Ablation (Current & Fixed) across seeds
    abl_cur_list, abl_fix_list, diag_list = [], [], []
    for s in seeds_list:
        res_abl = run_phase2_and_phase3(
            allow_synthetic_debug=dry_run,
            seed=s,
            epochs=epochs,
            mono_mode=mono_mode,
            eps=eps,
            cells_filter=target_cells,
            out_dir=str(metrics_dir / f"ablation_seed_{s}"),
            fig_dir=str(fig_dir / f"ablation_seed_{s}"),
            tmp_dir=str(tmp_root / "ablation"),
        )
        abl_cur_list.append(res_abl["current_df"])
        abl_fix_list.append(res_abl["fixed_df"])
        diag_list.append(res_abl["diagnosis"])

    df_abl_all = pd.concat(abl_cur_list + abl_fix_list, ignore_index=True)
    df_abl_sum = df_abl_all.groupby(["Formulation", "Dataset", "alpha", "beta", "Config"], as_index=False).agg(
        RMSE_mean=("RMSE", "mean"),
        RMSE_std=("RMSE", "std"),
        MAE_mean=("MAE", "mean"),
        MAE_std=("MAE", "std"),
        PPV_eps_mean=("PPV_eps (%)", "mean"),
        PPV_eps_std=("PPV_eps (%)", "std"),
        PPV_eps0_mean=("PPV_eps0 (%)", "mean"),
        PPV_eps0_std=("PPV_eps0 (%)", "std"),
        Cov90_mean=("Cov90 (%)", "mean"),
        Cov90_std=("Cov90 (%)", "std"),
        Plaus_mean=("Plausibility_Score", "mean"),
    )
    df_abl_sum["eps"] = eps
    df_abl_sum["mono_mode"] = mono_mode
    for c in ["RMSE_mean", "RMSE_std", "MAE_mean", "MAE_std"]:
        df_abl_sum[c] = df_abl_sum[c].round(4)
    for c in ["PPV_eps_mean", "PPV_eps_std", "PPV_eps0_mean", "PPV_eps0_std", "Cov90_mean", "Cov90_std", "Plaus_mean"]:
        df_abl_sum[c] = df_abl_sum[c].round(2)

    abl_all_csv = metrics_dir / f"{prefix}ablation_multiseed_per_cell.csv"
    abl_sum_csv = metrics_dir / f"{prefix}ablation_multiseed_summary.csv"
    df_abl_all.to_csv(abl_all_csv, index=False)
    df_abl_sum.to_csv(abl_sum_csv, index=False)

    # Step 2c: LOCO + Statistical Tests across seeds
    loco_frames = []
    loco_seed_stats = []
    for s in seeds_list:
        l_out_dir = str(metrics_dir / f"loco_seed_{s}")
        st_s = run_loco_experiment(
            allow_synthetic_debug=dry_run,
            seed=s,
            epochs=loco_epochs,
            mono_mode=mono_mode,
            mono_eps=eps,
            cells_filter=target_cells,
            out_dir=l_out_dir,
            tmp_dir=str(tmp_root / "loco"),
        )
        loco_seed_stats.append(st_s)
        loco_frames.append(pd.read_csv(st_s["loco_csv"]))

    df_loco_all = pd.concat(loco_frames, ignore_index=True)
    df_loco_cell_mean = (
        df_loco_all.groupby(["Dataset", "Held_Out_Cell", "Model"], as_index=False)
        .agg(
            RMSE_mean=("RMSE", "mean"),
            RMSE_std=("RMSE", "std"),
            MAE_mean=("MAE", "mean"),
            PPV_eps_mean=("PPV_eps (%)", "mean"),
        )
    )

    loco_all_csv = metrics_dir / f"{prefix}loco_multiseed_per_cell.csv"
    loco_mean_csv = metrics_dir / f"{prefix}loco_multiseed_summary.csv"
    df_loco_all.to_csv(loco_all_csv, index=False)
    df_loco_cell_mean.to_csv(loco_mean_csv, index=False)

    pooled_tests: List[Dict[str, Any]] = []
    if not df_loco_cell_mean.empty:
        piv = df_loco_cell_mean.pivot(index="Held_Out_Cell", columns="Model", values="RMSE_mean")
        for other in ("Physics-Only", "AI-Only (LSTM)"):
            if "Hybrid PINN" in piv.columns and other in piv.columns and len(piv) >= 2:
                a = piv["Hybrid PINN"].values
                b = piv[other].values
                t_stat, t_p = stats.ttest_rel(a, b)
                try:
                    w_stat, w_p = stats.wilcoxon(a, b)
                except ValueError:
                    w_stat, w_p = np.nan, np.nan
                pooled_tests.append({
                    "comparison": f"Hybrid PINN vs {other} (seed-averaged per cell)",
                    "n_cells": int(len(piv)),
                    "mean_diff_rmse": round(float(np.mean(a - b)), 5),
                    "paired_t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else None,
                    "paired_t_p": round(float(t_p), 6) if np.isfinite(t_p) else None,
                    "wilcoxon_stat": round(float(w_stat), 4) if np.isfinite(w_stat) else None,
                    "wilcoxon_p": round(float(w_p), 6) if np.isfinite(w_p) else None,
                })

    loco_stats_json = metrics_dir / f"{prefix}loco_multiseed_stats.json"
    with open(loco_stats_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "provenance": provenance,
                "seeds": seeds_list,
                "pooled_seed_averaged_tests": pooled_tests,
                "per_seed_tests": loco_seed_stats,
            },
            f,
            indent=2,
        )

    # Step 2d: Split Conformal & Drift Diagnostics across seeds
    conf_frames, drift_frames = [], []
    for s in seeds_list:
        dfc, dfd = run_conformal_experiment(
            allow_synthetic_debug=dry_run,
            seed=s,
            epochs=epochs,
            mono_mode=mono_mode,
            mono_eps=eps,
            cells_filter=target_cells,
            out_dir=str(metrics_dir / f"conformal_seed_{s}"),
            fig_dir=str(fig_dir / f"conformal_seed_{s}"),
            tmp_dir=str(tmp_root / "conformal"),
        )
        conf_frames.append(dfc)
        drift_frames.append(dfd)

    df_conf_all = pd.concat(conf_frames, ignore_index=True)
    df_drift_all = pd.concat(drift_frames, ignore_index=True)
    df_conf_sum = df_conf_all.groupby(["Calibration_Scheme", "Alpha", "Nominal_Coverage (%)"], as_index=False).agg(
        PICP_mean=("PICP_Coverage (%)", "mean"),
        PICP_std=("PICP_Coverage (%)", "std"),
        MPIW_mean=("MPIW_Width (Ah)", "mean"),
        MPIW_std=("MPIW_Width (Ah)", "std"),
        q_hat_mean=("q_hat (Ah)", "mean"),
    )
    for c in ["PICP_mean", "PICP_std"]:
        df_conf_sum[c] = df_conf_sum[c].round(2)
    for c in ["MPIW_mean", "MPIW_std", "q_hat_mean"]:
        df_conf_sum[c] = df_conf_sum[c].round(4)

    conf_all_csv = metrics_dir / f"{prefix}conformal_multiseed_per_cell.csv"
    conf_sum_csv = metrics_dir / f"{prefix}conformal_multiseed_summary.csv"
    drift_all_csv = metrics_dir / f"{prefix}conformal_drift_multiseed.csv"
    df_conf_all.to_csv(conf_all_csv, index=False)
    df_conf_sum.to_csv(conf_sum_csv, index=False)
    df_drift_all.to_csv(drift_all_csv, index=False)

    # Step 3: Paper Figures (PDF + >=300 dpi PNG) and figure_mapping.csv
    mapping_rows = _generate_paper_figures(
        ds_summary=df_ds_sum,
        cell_summary=df_cell_sum,
        ablation_summary=df_abl_sum,
        conf_summary=df_conf_sum,
        fig_dir=fig_dir,
        prefix=prefix,
        eps=eps,
        mono_mode=mono_mode,
    )
    for row in mapping_rows:
        row["cells_included"] = ",".join(target_cells)
        row["seeds"] = ",".join(str(s) for s in seeds_list)
        row["provenance"] = provenance
    fig_map_csv = out_root / f"{prefix}figure_mapping.csv"
    pd.DataFrame(mapping_rows).to_csv(fig_map_csv, index=False)

    # Step 4: Write SUMMARY_FOR_PAPER.md with all 7 required sections
    summary_md_path = out_root / f"{prefix}SUMMARY_FOR_PAPER.md"
    diag0 = diag_list[0] if diag_list else {}
    cell_lines = [
        f"- `{r['cell_id']}` ({r['dataset']}): {r['cycles']} valid discharge cycles; "
        f"q0={r['first_valid_capacity_ah']} Ah, final={r['final_capacity_ah']} Ah "
        f"(final SOH={r['final_soh']}); flags={r['implausibility_flags'] or 'None'}"
        for r in check_report["cells"]
    ]
    md_sections = [
        f"# {'SYNTHETIC_DEBUG_ONLY — DO NOT USE IN PAPER' if dry_run else 'ACET 2027 Paper 476 — Verified Paper-Facing Summary'}",
        "",
        f"- **Provenance**: `{provenance}`",
        f"- **Seeds**: `{seeds_list}`",
        f"- **Eq. 6 PPV Threshold (`eps`)**: `{eps}` (sensitivity run at `0.0` included)",
        f"- **Eq. 5 Monotonicity Variant (`mono_mode`)**: `{mono_mode}` (`normalize_soh=True` via `capacity / first_valid_discharge_capacity`)",
        "",
        "## 1. Dataset Summary",
        *cell_lines,
        f"- CALCE duplicate diagnostic CSV: `{check_report.get('calce_duplicate_report')}`",
        "",
        "## 2. Model Comparison & 4-Configuration Ablation Tables",
        "### Dataset-Averaged Model Comparison (Table I / Fig. 1)",
        _df_to_markdown_table(df_ds_sum),
        "",
        "### 4-Configuration Monotonicity & Physics Ablation (Table II)",
        _df_to_markdown_table(df_abl_sum),
        "",
        "## 3. Monotonicity Loss Diagnosis & Fix Summary",
        f"- Bug (a) coupled skip when `alpha=0`: `{diag0.get('bug_a_skipped_when_alpha_zero')}`",
        f"- Bug (b) shuffled batch non-consecutive pair fraction (`dt != 1`): `{diag0.get('bug_b_shuffled_nonconsecutive_pair_fraction')}`",
        f"- Bug (c) z-scored cycle clamping (`c_scaled < 1.0`) fraction: `{diag0.get('bug_c_zscored_cycle_clamped_fraction')}`",
        f"- Mean Eq. 6 PPV across seeds/datasets reported above at both `eps={eps}` (`PPV_eps_mean`) and `eps=0.0` (`PPV_eps0_mean`).",
        "",
        "## 4. LOCO & Statistical Test Summary",
        "```json",
        json.dumps(pooled_tests, indent=2),
        "```",
        "",
        "## 5. Conformal Calibration & Drift Summary",
        _df_to_markdown_table(df_conf_sum),
        "",
        "### Residual Drift Summary (KS & Mann-Whitney p-values, Shift Ratio)",
        f"- Mean test/val |residual| shift ratio across cells/seeds: `{df_drift_all['mean_shift_ratio'].mean():.3f}`",
        f"- Runs with significant chronological drift (`p < 0.05`): `{int(df_drift_all['significant_shift_p05'].sum())}/{len(df_drift_all)}`",
        "",
        "## 6. Recommended Replacement Text Snippets",
        f"- Define State-of-Health uniformly as $\\mathrm{{SOH}}(k) = Q(k) / Q_0$, where $Q_0$ is each cell's first valid discharge capacity.",
        f"- Report Eq. 6 PPV strictly on $[0, 1]$ SOH scale sorted by discharge cycle index at $\\varepsilon = {eps}$ alongside sensitivity $\\varepsilon = 0.0$.",
        "- Keep `Plausibility_Score` from `PhysicalPlausibilityEngine` explicitly separate from Eq. 6 PPV.",
        "- Report split conformal under-coverage in late-cycle extrapolation jointly with the Kolmogorov-Smirnov residual drift statistics.",
        "",
        "## 7. Pending Author Choices",
        "1. Primary $\\varepsilon$ in paper Eq. 6: `1e-3` (default) vs `0.0` vs other noise floor.",
        "2. Paper Eq. 5 monotonicity term: `consecutive_pred` (`max(0, y_hat[k] - y_hat[k-1] - eps)`) vs `prev_true` (`max(0, y_hat[k] - y[k-1] - eps)`).",
        "3. Confirm canonical SOH normalization `Q / Q_first_valid_discharge` vs manufacturer rated nominal Ah.",
        "4. Final wording choices for Section IV statistical power limitations (`CS2_33`..`CS2_38`, `B0005`..`B0018`).",
    ]
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(md_sections) + "\n")

    # Step 5: Write provenance manifest
    all_outputs = [
        str(main_all_csv),
        str(ds_sum_csv),
        str(cell_sum_csv),
        str(abl_all_csv),
        str(abl_sum_csv),
        str(loco_all_csv),
        str(loco_mean_csv),
        str(loco_stats_json),
        str(conf_all_csv),
        str(conf_sum_csv),
        str(drift_all_csv),
        str(fig_map_csv),
        str(summary_md_path),
    ] + [r["pdf_path"] for r in mapping_rows] + [r["png_path"] for r in mapping_rows]

    manifest_path = write_provenance_manifest(
        run_name="paper_pipeline",
        provenance=provenance,
        seed=seeds_list,
        file_records=file_records,
        outputs=all_outputs,
        out_dir=str(out_root),
        notes=f"Unified ACET 2027 Paper 476 pipeline ({'SYNTHETIC_DEBUG_ONLY DRY-RUN' if dry_run else 'VERIFIED REAL DATA'}).",
        extra_metadata={
            "eps": eps,
            "mono_mode": mono_mode,
            "epochs": epochs,
            "loco_epochs": loco_epochs,
            "cells": target_cells,
            "calce_duplicate_report": check_report.get("calce_duplicate_report"),
        },
    )
    canonical_manifest = out_root / f"{prefix}manifest.json"
    canonical_manifest.write_text(manifest_path.read_text(encoding="utf-8"), encoding="utf-8")

    return {
        "provenance": provenance,
        "out_root": str(out_root),
        "manifest_path": str(canonical_manifest),
        "summary_md_path": str(summary_md_path),
        "figure_mapping_csv": str(fig_map_csv),
        "outputs_count": len(all_outputs),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Unified ACET 2027 Paper 476 Experiment & Figure Pipeline")
    parser.add_argument("--cells", nargs="+", default=None, help="Optional subset of cell IDs (default: all 10 real cells)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="Random seeds (default: 42 43 44)")
    parser.add_argument("--eps", type=float, default=1e-3, help="Primary Eq. 6 PPV threshold on 0-1 SOH (default: 1e-3)")
    parser.add_argument("--mono-mode", choices=["consecutive_pred", "prev_true"], default="consecutive_pred", help="Eq. 5 monotonicity term variant")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs for main/ablation/conformal models")
    parser.add_argument("--loco-epochs", type=int, default=80, help="Max epochs for LOCO models")
    parser.add_argument("--dry-run", action="store_true", help="Smoke-test end-to-end on data/synthetic_demo/ (writes SYNTHETIC_DEBUG_ONLY_ files outside results/paper_facing/)")
    args = parser.parse_args()

    res = run_paper_pipeline(
        cells_filter=args.cells,
        seeds=args.seeds,
        eps=args.eps,
        mono_mode=args.mono_mode,
        epochs=args.epochs,
        loco_epochs=args.loco_epochs,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2))
