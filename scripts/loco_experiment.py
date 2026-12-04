"""
Leave-One-Cell-Out (LOCO) Cross-Validation & Statistical Significance Testing (Phase 4).

Holds out each cell within its dataset group (NASA PCoE; CALCE CS2), trains
Physics-Only, AI-Only (LSTM), and Hybrid PINN on the remaining cells (with
scaler fitted strictly on training cells), evaluates on the full held-out cell,
computes Eq. 6 PPV (%) on 0-1 normalized SOH, and runs paired t-test and Wilcoxon
signed-rank tests across held-out cells.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
from scipy import stats
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.provenance import load_verified_dataset_cells, write_provenance_manifest
from src.data.unified_dataset import BatterySequenceDataset, create_sequences_from_cell
from src.evaluation.metrics import compute_regression_metrics, ppv_violation_details
from src.evaluation.physics_checks import PhysicalPlausibilityEngine
from src.features.extractor import FeatureExtractor
from src.models.ai_lstm import AIBatteryLSTM
from src.models.pinn_lstm import PINNBatteryLSTM
from src.physics.baseline import PhysicsOnlyBaseline
from src.physics.fitting import select_best_physics_equation
from src.preprocessing.scaler import FeatureScaler
from src.training.trainer import BatteryModelTrainer
from src.utils.logger import setup_logger
from src.utils.seed import set_seed

logger = setup_logger("loco_experiment")


def _build_pooled_sequences(
    dfs: List[pd.DataFrame],
    scaler: FeatureScaler,
    feature_cols: List[str],
    seq_length: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, cs, qs = [], [], [], []
    for df in dfs:
        df_s = scaler.transform(df)
        x, y, c, q = create_sequences_from_cell(df_s, feature_cols, target_col="capacity", seq_length=seq_length)
        xs.append(x)
        ys.append(y)
        cs.append(c)
        qs.append(q)
    return (
        np.concatenate(xs, axis=0),
        np.concatenate(ys, axis=0),
        np.concatenate(cs, axis=0),
        np.concatenate(qs, axis=0),
    )


def run_loco_experiment(
    allow_synthetic_debug: bool = False,
    seed: int = 42,
    epochs: int = 80,
    mono_mode: str = "consecutive_pred",
    mono_eps: float = 1e-3,
    cells_filter: Optional[List[str]] = None,
    out_dir: str = "results/metrics",
    tmp_dir: str = "artifacts/loco_tmp",
) -> Dict[str, Any]:
    set_seed(seed)
    provenance, cells_map, file_records = load_verified_dataset_cells(
        allow_synthetic_debug=allow_synthetic_debug,
        cells_filter=cells_filter,
    )
    prefix = "SYNTHETIC_DEBUG_ONLY_" if provenance != "REAL" else ""

    extractor = FeatureExtractor()
    plausibility = PhysicalPlausibilityEngine()
    feature_cols = FeatureExtractor.DEFAULT_FEATURE_COLS
    seq_length = 5

    # Partition cells by dataset family (NASA vs CALCE)
    groups: Dict[str, Dict[str, pd.DataFrame]] = {"nasa": {}, "calce": {}}
    for cid, (dname, df) in cells_map.items():
        groups[dname][cid] = extractor.extract_features(df)

    missing_calce = [c for c in ["CS2_33", "CS2_34", "CS2_35", "CS2_36", "CS2_37", "CS2_38"] if c not in groups["calce"]]
    results_rows: List[Dict[str, Any]] = []

    for dname, cell_dict in groups.items():
        cell_ids = list(cell_dict.keys())
        if len(cell_ids) < 2:
            logger.warning(f"Skipping LOCO for {dname}: fewer than 2 cells available.")
            continue

        for held_out_cid in cell_ids:
            set_seed(seed)
            test_df = cell_dict[held_out_cid]
            test_q0 = float(test_df["capacity"].iloc[0])
            train_cells = [cell_dict[c] for c in cell_ids if c != held_out_cid]

            # Chronological 80/20 split per training cell for early-stopping val set without test leakage
            tr_dfs, va_dfs = [], []
            for tc in train_cells:
                cut = int(len(tc) * 0.80)
                tr_dfs.append(tc.iloc[:cut].copy())
                va_dfs.append(tc.iloc[cut:].copy())
            tr_concat = pd.concat(tr_dfs, ignore_index=True)

            scaler = FeatureScaler(feature_cols=feature_cols)
            scaler.fit(tr_concat)

            tr_seq = _build_pooled_sequences(tr_dfs, scaler, feature_cols, seq_length)
            va_seq = _build_pooled_sequences(va_dfs, scaler, feature_cols, seq_length)
            te_seq = _build_pooled_sequences([test_df], scaler, feature_cols, seq_length)

            train_loader = DataLoader(BatterySequenceDataset(*tr_seq), batch_size=32, shuffle=False)
            val_loader = DataLoader(BatterySequenceDataset(*va_seq), batch_size=32, shuffle=False)
            test_loader = DataLoader(BatterySequenceDataset(*te_seq), batch_size=32, shuffle=False)

            y_true = test_df["capacity"].values[seq_length - 1 :]
            test_cycles = test_df["cycle"].values[seq_length - 1 :]

            # 1. Physics-Only Baseline fitted on pooled training cells
            phys_q0 = float(tr_concat["capacity"].mean())
            phys = PhysicsOnlyBaseline()
            phys.fit(tr_concat["cycle"].values, tr_concat["capacity"].values, q0_initial=phys_q0)
            y_pred_phys = phys.predict(test_cycles)
            m_phys = compute_regression_metrics(y_true, y_pred_phys)
            p_phys = plausibility.evaluate_plausibility(y_pred_phys, held_out_cid)
            ppv_phys_e = ppv_violation_details({held_out_cid: (test_cycles, y_pred_phys / test_q0)}, eps=mono_eps)
            ppv_phys_0 = ppv_violation_details({held_out_cid: (test_cycles, y_pred_phys / test_q0)}, eps=0.0)

            # 2. AI-Only LSTM
            set_seed(seed)
            ai_model = AIBatteryLSTM(input_size=len(feature_cols), hidden_size=64, num_layers=2, dropout=0.2)
            ai_trainer = BatteryModelTrainer(
                model=ai_model,
                experiment_id=f"LOCO_{dname}_{held_out_cid}_AI_s{seed}",
                output_dir=f"{tmp_dir}/s{seed}/{dname}_{held_out_cid}_ai",
                is_pinn=False,
                epochs=epochs,
                patience=20,
                seed=seed,
            )
            ai_trainer.fit(train_loader, val_loader)
            ai_model.eval()
            ai_preds = []
            with torch.no_grad():
                for X_b, _, _, _ in test_loader:
                    ai_preds.extend(ai_model(X_b).squeeze(-1).numpy())
            y_pred_ai = np.array(ai_preds, dtype=np.float64)
            m_ai = compute_regression_metrics(y_true, y_pred_ai)
            p_ai = plausibility.evaluate_plausibility(y_pred_ai, held_out_cid)
            ppv_ai_e = ppv_violation_details({held_out_cid: (test_cycles, y_pred_ai / test_q0)}, eps=mono_eps)
            ppv_ai_0 = ppv_violation_details({held_out_cid: (test_cycles, y_pred_ai / test_q0)}, eps=0.0)

            # 3. Hybrid PINN (fixed decoupled formulation)
            set_seed(seed)
            best_eq, phys_params, _ = select_best_physics_equation(
                tr_concat["cycle"].values, tr_concat["capacity"].values, q0_initial=phys_q0
            )
            c_mean = float(scaler.means.get("cycle", 0.0))
            c_std = float(scaler.stds.get("cycle", 1.0))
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
                mono_eps=mono_eps,
                normalize_soh=True,
            )
            pinn_trainer = BatteryModelTrainer(
                model=pinn_model,
                experiment_id=f"LOCO_{dname}_{held_out_cid}_PINN_s{seed}",
                output_dir=f"{tmp_dir}/s{seed}/{dname}_{held_out_cid}_pinn",
                is_pinn=True,
                epochs=epochs,
                patience=20,
                seed=seed,
            )
            pinn_trainer.fit(train_loader, val_loader)
            pinn_model.eval()
            pinn_preds = []
            with torch.no_grad():
                for X_b, _, _, _ in test_loader:
                    pinn_preds.extend(pinn_model(X_b).squeeze(-1).numpy())
            y_pred_pinn = np.array(pinn_preds, dtype=np.float64)
            m_pinn = compute_regression_metrics(y_true, y_pred_pinn)
            p_pinn = plausibility.evaluate_plausibility(y_pred_pinn, held_out_cid)
            ppv_pinn_e = ppv_violation_details({held_out_cid: (test_cycles, y_pred_pinn / test_q0)}, eps=mono_eps)
            ppv_pinn_0 = ppv_violation_details({held_out_cid: (test_cycles, y_pred_pinn / test_q0)}, eps=0.0)

            for m_name, m_dict, p_dict, ppv_e_dict, ppv_0_dict in [
                ("Physics-Only", m_phys, p_phys, ppv_phys_e, ppv_phys_0),
                ("AI-Only (LSTM)", m_ai, p_ai, ppv_ai_e, ppv_ai_0),
                ("Hybrid PINN", m_pinn, p_pinn, ppv_pinn_e, ppv_pinn_0),
            ]:
                results_rows.append({
                    "Dataset": dname.upper(),
                    "Held_Out_Cell": held_out_cid,
                    "Model": m_name,
                    "RMSE": round(m_dict["rmse"], 4),
                    "MAE": round(m_dict["mae"], 4),
                    "R2": round(m_dict["r2"], 4),
                    "PPV_eps (%)": round(ppv_e_dict["ppv_pct"], 2),
                    "PPV_eps0 (%)": round(ppv_0_dict["ppv_pct"], 2),
                    "Plausibility_Score": p_dict["plausibility_score"],
                    "eps": mono_eps,
                    "mono_mode": mono_mode,
                    "Seed": seed,
                    "Provenance": provenance,
                })

    df_loco = pd.DataFrame(results_rows)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    loco_csv = out_path / f"{prefix}loco_results.csv"
    df_loco.to_csv(loco_csv, index=False)

    # Statistical paired tests across all held-out cells (n cells)
    tests_list: List[Dict[str, Any]] = []
    cells_included: List[str] = []
    if not df_loco.empty:
        piv_rmse = df_loco.pivot(index="Held_Out_Cell", columns="Model", values="RMSE")
        cells_included = list(piv_rmse.index)
        n_cells = len(piv_rmse)

        def _paired_tests(a: np.ndarray, b: np.ndarray, label: str) -> Dict[str, Any]:
            if len(a) < 2:
                return {
                    "comparison": label,
                    "n_cells": int(len(a)),
                    "mean_diff_rmse": round(float(np.mean(a - b)), 5) if len(a) else None,
                    "paired_t_stat": None,
                    "paired_t_p": None,
                    "wilcoxon_stat": None,
                    "wilcoxon_p": None,
                }
            t_stat, t_p = stats.ttest_rel(a, b)
            try:
                w_stat, w_p = stats.wilcoxon(a, b)
            except ValueError:
                w_stat, w_p = np.nan, np.nan
            return {
                "comparison": label,
                "n_cells": int(len(a)),
                "mean_diff_rmse": round(float(np.mean(a - b)), 5),
                "paired_t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else None,
                "paired_t_p": round(float(t_p), 6) if np.isfinite(t_p) else None,
                "wilcoxon_stat": round(float(w_stat), 4) if np.isfinite(w_stat) else None,
                "wilcoxon_p": round(float(w_p), 6) if np.isfinite(w_p) else None,
            }

        tests_list = [
            _paired_tests(piv_rmse["Hybrid PINN"].values, piv_rmse["Physics-Only"].values, "Hybrid PINN vs Physics-Only"),
            _paired_tests(piv_rmse["Hybrid PINN"].values, piv_rmse["AI-Only (LSTM)"].values, "Hybrid PINN vs AI-Only (LSTM)"),
        ]
    else:
        n_cells = 0

    stat_summary = {
        "provenance": provenance,
        "seed": seed,
        "mono_mode": mono_mode,
        "eps": mono_eps,
        "n_cells": int(n_cells),
        "cells_included": cells_included,
        "missing_calce_cells": missing_calce,
        "loco_csv": str(loco_csv),
        "power_limitation_note": (
            f"Sample size n={n_cells} (missing {missing_calce}) limits statistical power "
            "for non-parametric Wilcoxon and paired t-tests."
        ),
        "tests": tests_list,
    }

    stats_json = out_path / f"{prefix}loco_statistical_tests.json"
    with open(stats_json, "w", encoding="utf-8") as f:
        json.dump(stat_summary, f, indent=2)

    write_provenance_manifest(
        run_name="loco_experiment",
        provenance=provenance,
        seed=seed,
        file_records=file_records,
        outputs=[str(loco_csv), str(stats_json)],
        out_dir=out_dir,
        notes=f"LOCO cross-validation on {n_cells} cells (mono_mode={mono_mode}, eps={mono_eps}); missing CALCE: {missing_calce}.",
        extra_metadata={"mono_mode": mono_mode, "eps": mono_eps},
    )
    return stat_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Leave-One-Cell-Out (LOCO) Statistical Validation")
    parser.add_argument("--synthetic-debug", action="store_true", help="Allow running on synthetic demo CSVs (SYNTHETIC_DEBUG_ONLY outputs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--mono-mode", choices=["consecutive_pred", "prev_true"], default="consecutive_pred")
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--cells", nargs="+", default=None)
    args = parser.parse_args()
    run_loco_experiment(
        allow_synthetic_debug=args.synthetic_debug,
        seed=args.seed,
        epochs=args.epochs,
        mono_mode=args.mono_mode,
        mono_eps=args.eps,
        cells_filter=args.cells,
    )
