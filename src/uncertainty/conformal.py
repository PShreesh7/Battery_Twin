"""
Split Conformal Prediction & Distribution-Shift Diagnostics (Phase 5).

Implements distribution-free split conformal prediction using absolute residuals
|y - y_hat| calibrated on:
  (1) each cell's chronological validation split (15% holdout), and
  (2) cross-cell Leave-One-Cell-Out (LOCO) validation residuals.

Includes Kolmogorov-Smirnov & Mann-Whitney drift checks between calibration and test
residual distributions to diagnose chronological distribution shift / under-coverage.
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.data.provenance import load_verified_dataset_cells, write_provenance_manifest
from src.data.unified_dataset import BatterySequenceDataset, prepare_temporal_splits
from src.features.extractor import FeatureExtractor
from src.models.pinn_lstm import PINNBatteryLSTM
from src.physics.fitting import select_best_physics_equation
from src.training.trainer import BatteryModelTrainer
from src.uncertainty.calibration import evaluate_uncertainty_calibration
from src.utils.seed import set_seed
from src.utils.logger import setup_logger

logger = setup_logger("conformal")


class SplitConformalPredictor:
    """Distribution-free split conformal prediction with nonconformity score s_i = |y_i - y_hat_i|."""

    def __init__(self, alpha: float = 0.10):
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.cal_scores: Optional[np.ndarray] = None
        self.q_hat: Optional[float] = None

    def fit(self, y_cal: np.ndarray, y_hat_cal: np.ndarray) -> float:
        y_c = np.asarray(y_cal, dtype=np.float64).reshape(-1)
        yh_c = np.asarray(y_hat_cal, dtype=np.float64).reshape(-1)
        if len(y_c) == 0:
            raise ValueError("Calibration set cannot be empty.")
        scores = np.abs(y_c - yh_c)
        self.cal_scores = scores
        n = len(scores)
        q_level = np.ceil((n + 1) * (1.0 - self.alpha)) / n
        if q_level >= 1.0:
            self.q_hat = float(np.max(scores))
        else:
            self.q_hat = float(np.quantile(scores, q_level, method="higher"))
        return self.q_hat

    def predict_intervals(self, y_hat_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if self.q_hat is None:
            raise RuntimeError("SplitConformalPredictor must be fitted before calling predict_intervals().")
        yh = np.asarray(y_hat_test, dtype=np.float64).reshape(-1)
        return yh - self.q_hat, yh + self.q_hat


def diagnose_residual_drift(
    cal_residuals: np.ndarray,
    test_residuals: np.ndarray,
) -> Dict[str, Any]:
    """Compare calibration vs test absolute nonconformity score distributions for chronological drift."""
    c = np.asarray(cal_residuals, dtype=np.float64).reshape(-1)
    t = np.asarray(test_residuals, dtype=np.float64).reshape(-1)
    ks_stat, ks_p = stats.ks_2samp(c, t)
    mw_stat, mw_p = stats.mannwhitneyu(c, t, alternative="two-sided")
    return {
        "n_cal": int(len(c)),
        "n_test": int(len(t)),
        "cal_abs_mean": round(float(np.mean(c)), 5),
        "cal_abs_std": round(float(np.std(c, ddof=1)) if len(c) > 1 else 0.0, 5),
        "cal_abs_q90": round(float(np.quantile(c, 0.90)), 5),
        "test_abs_mean": round(float(np.mean(t)), 5),
        "test_abs_std": round(float(np.std(t, ddof=1)) if len(t) > 1 else 0.0, 5),
        "test_abs_q90": round(float(np.quantile(t, 0.90)), 5),
        "mean_shift_ratio": round(float(np.mean(t) / max(1e-8, np.mean(c))), 3),
        "ks_statistic": round(float(ks_stat), 4),
        "ks_p_value": round(float(ks_p), 6),
        "mannwhitney_p_value": round(float(mw_p), 6),
        "significant_shift_p05": bool(ks_p < 0.05 or mw_p < 0.05),
    }


def _train_or_predict_pinn_splits(
    cell_id: str,
    df: pd.DataFrame,
    seed: int = 42,
    epochs: int = 100,
    mono_mode: str = "consecutive_pred",
    mono_eps: float = 1e-3,
    tmp_dir: Path = Path("artifacts/conformal_tmp"),
) -> Dict[str, np.ndarray]:
    """Train fixed-seed PINN on train slice and return val/test predictions and targets."""
    set_seed(seed)
    extractor = FeatureExtractor()
    df_feat = extractor.extract_features(df)
    feature_cols = FeatureExtractor.DEFAULT_FEATURE_COLS
    seq_length = 5

    splits = prepare_temporal_splits(df_feat, feature_cols, target_col="capacity", seq_length=seq_length)
    scaler = splits["scaler"]
    train_data, val_data, test_data = splits["train"], splits["val"], splits["test"]
    raw_train_df = splits["raw_splits"][0]

    q0 = float(raw_train_df["capacity"].iloc[0])
    best_eq, phys_params, _ = select_best_physics_equation(
        raw_train_df["cycle"].values, raw_train_df["capacity"].values, q0_initial=q0
    )

    c_mean = float(scaler.means.get("cycle", 0.0))
    c_std = float(scaler.stds.get("cycle", 1.0))

    train_loader = DataLoader(BatterySequenceDataset(*train_data), batch_size=16, shuffle=False)
    val_loader = DataLoader(BatterySequenceDataset(*val_data), batch_size=16, shuffle=False)
    test_loader = DataLoader(BatterySequenceDataset(*test_data), batch_size=16, shuffle=False)

    model = PINNBatteryLSTM(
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
    trainer = BatteryModelTrainer(
        model=model,
        experiment_id=f"CONF_{cell_id}_s{seed}",
        output_dir=str(tmp_dir / f"s{seed}" / cell_id),
        is_pinn=True,
        epochs=epochs,
        patience=25,
        seed=seed,
    )
    trainer.fit(train_loader, val_loader)
    model.eval()

    def _collect(loader):
        preds, trues, cycs = [], [], []
        with torch.no_grad():
            for X_b, y_b, c_b, _ in loader:
                preds.extend(model(X_b).squeeze(-1).numpy())
                trues.extend(y_b.squeeze(-1).numpy())
                cycs.extend((c_b.squeeze(-1).numpy() * c_std) + c_mean)
        return np.array(trues), np.array(preds), np.array(cycs)

    y_val, yhat_val, c_val = _collect(val_loader)
    y_test, yhat_test, c_test = _collect(test_loader)
    return {
        "y_val": y_val,
        "yhat_val": yhat_val,
        "cycles_val": c_val,
        "y_test": y_test,
        "yhat_test": yhat_test,
        "cycles_test": c_test,
    }


def run_conformal_experiment(
    allow_synthetic_debug: bool = False,
    seed: int = 42,
    epochs: int = 100,
    mono_mode: str = "consecutive_pred",
    mono_eps: float = 1e-3,
    cells_filter: Optional[List[str]] = None,
    out_dir: str = "results/metrics",
    fig_dir: str = "results/figures/uncertainty",
    tmp_dir: str = "artifacts/conformal_tmp",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run per-cell chronological split conformal AND LOCO cross-cell conformal prediction."""
    set_seed(seed)
    provenance, cells_map, file_records = load_verified_dataset_cells(
        allow_synthetic_debug=allow_synthetic_debug,
        cells_filter=cells_filter,
    )
    prefix = "SYNTHETIC_DEBUG_ONLY_" if provenance != "REAL" else ""

    per_cell_outputs: Dict[str, Dict[str, np.ndarray]] = {}
    dataset_of: Dict[str, str] = {}
    for cid, (dname, df) in cells_map.items():
        logger.info(f"Running conformal calibration predictions for {cid} ({dname})...")
        per_cell_outputs[cid] = _train_or_predict_pinn_splits(
            cid,
            df,
            seed=seed,
            epochs=epochs,
            mono_mode=mono_mode,
            mono_eps=mono_eps,
            tmp_dir=Path(tmp_dir),
        )
        dataset_of[cid] = dname.upper()

    rows: List[Dict[str, Any]] = []
    drift_rows: List[Dict[str, Any]] = []

    for cid, out in per_cell_outputs.items():
        cal_abs = np.abs(out["y_val"] - out["yhat_val"])
        test_abs = np.abs(out["y_test"] - out["yhat_test"])
        drift = diagnose_residual_drift(cal_abs, test_abs)
        drift["Dataset"] = dataset_of[cid]
        drift["Cell"] = cid
        drift["Seed"] = seed
        drift["Provenance"] = provenance
        drift_rows.append(drift)

        # Cross-cell LOCO calibration scores (pooled val residuals from all OTHER cells)
        other_vals = [o for other_cid, o in per_cell_outputs.items() if other_cid != cid]
        has_loco = len(other_vals) > 0
        if has_loco:
            loco_y_cal = np.concatenate([o["y_val"] for o in other_vals])
            loco_yhat_cal = np.concatenate([o["yhat_val"] for o in other_vals])

        for alpha in (0.10, 0.05):
            nom_pct = round((1.0 - alpha) * 100.0, 1)

            # 1. Per-cell chronological split conformal
            cp_local = SplitConformalPredictor(alpha=alpha)
            q_local = cp_local.fit(out["y_val"], out["yhat_val"])
            low_l, high_l = cp_local.predict_intervals(out["yhat_test"])
            cal_l = evaluate_uncertainty_calibration(out["y_test"], low_l, high_l, nominal_confidence=1.0 - alpha)
            rows.append({
                "Dataset": dataset_of[cid],
                "Cell": cid,
                "Calibration_Scheme": "PerCell_Val15",
                "Alpha": alpha,
                "Nominal_Coverage (%)": nom_pct,
                "n_cal": len(out["y_val"]),
                "n_test": len(out["y_test"]),
                "q_hat (Ah)": round(q_local, 4),
                "PICP_Coverage (%)": cal_l["picp_empirical_coverage"],
                "MPIW_Width (Ah)": cal_l["mpiw_mean_width"],
                "Coverage_Error (%)": cal_l["coverage_error"],
                "Seed": seed,
                "Provenance": provenance,
            })

            # 2. Cross-cell LOCO split conformal
            if has_loco:
                cp_loco = SplitConformalPredictor(alpha=alpha)
                q_loco = cp_loco.fit(loco_y_cal, loco_yhat_cal)
                low_c, high_c = cp_loco.predict_intervals(out["yhat_test"])
                cal_c = evaluate_uncertainty_calibration(out["y_test"], low_c, high_c, nominal_confidence=1.0 - alpha)
                rows.append({
                    "Dataset": dataset_of[cid],
                    "Cell": cid,
                    "Calibration_Scheme": "CrossCell_LOCO",
                    "Alpha": alpha,
                    "Nominal_Coverage (%)": nom_pct,
                    "n_cal": len(loco_y_cal),
                    "n_test": len(out["y_test"]),
                    "q_hat (Ah)": round(q_loco, 4),
                    "PICP_Coverage (%)": cal_c["picp_empirical_coverage"],
                    "MPIW_Width (Ah)": cal_c["mpiw_mean_width"],
                    "Coverage_Error (%)": cal_c["coverage_error"],
                    "Seed": seed,
                    "Provenance": provenance,
                })

    df_conf = pd.DataFrame(rows)
    df_drift = pd.DataFrame(drift_rows)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    conf_csv = out_path / f"{prefix}conformal_coverage.csv"
    drift_csv = out_path / f"{prefix}conformal_drift_diagnostics.csv"
    df_conf.to_csv(conf_csv, index=False)
    df_drift.to_csv(drift_csv, index=False)

    fig_root = Path(fig_dir)
    fig_root.mkdir(parents=True, exist_ok=True)
    fig_path = fig_root / f"{prefix}conformal_coverage.png"

    sub90 = df_conf[df_conf["Alpha"] == 0.10]
    cells_unique = list(per_cell_outputs.keys())
    if cells_unique:
        x = np.arange(len(cells_unique))
        width = 0.36
        local_cov = [
            float(sub90[(sub90["Cell"] == c) & (sub90["Calibration_Scheme"] == "PerCell_Val15")]["PICP_Coverage (%)"].iloc[0])
            for c in cells_unique
        ]
        plt.figure(figsize=(10, 5), dpi=300)
        if "CrossCell_LOCO" in sub90["Calibration_Scheme"].values:
            loco_cov = [
                float(sub90[(sub90["Cell"] == c) & (sub90["Calibration_Scheme"] == "CrossCell_LOCO")]["PICP_Coverage (%)"].iloc[0])
                for c in cells_unique
            ]
            plt.bar(x - width / 2, local_cov, width, label="Per-Cell Val (15%)", color="#087F8C")
            plt.bar(x + width / 2, loco_cov, width, label="Cross-Cell LOCO", color="#D97706")
        else:
            plt.bar(x, local_cov, width, label="Per-Cell Val (15%)", color="#087F8C")
        plt.axhline(90.0, color="#C63D4F", linestyle="--", linewidth=1.5, label="Nominal 90% Target")
        plt.xticks(x, cells_unique)
        plt.ylabel("Empirical PICP Coverage (%)")
        plt.ylim(0, 108)
        title_tag = " [SYNTHETIC_DEBUG_ONLY]" if provenance != "REAL" else ""
        plt.title(f"Split Conformal Coverage (alpha=0.10) by Cell{title_tag}")
        plt.legend()
        plt.grid(axis="y", linestyle=":", alpha=0.6)
        plt.tight_layout()
        plt.savefig(fig_path)
        plt.close()

    write_provenance_manifest(
        run_name="conformal_prediction",
        provenance=provenance,
        seed=seed,
        file_records=file_records,
        outputs=[str(conf_csv), str(drift_csv), str(fig_path)],
        out_dir=out_dir,
        notes=f"Split conformal coverage + chronological residual drift diagnostics (mono_mode={mono_mode}, eps={mono_eps}).",
        extra_metadata={"mono_mode": mono_mode, "eps": mono_eps},
    )
    return df_conf, df_drift


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Split Conformal Prediction Experiment")
    parser.add_argument("--synthetic-debug", action="store_true", help="Allow running on synthetic demo CSVs (outputs labeled SYNTHETIC_DEBUG_ONLY)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--mono-mode", choices=["consecutive_pred", "prev_true"], default="consecutive_pred")
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--cells", nargs="+", default=None)
    args = parser.parse_args()
    run_conformal_experiment(
        allow_synthetic_debug=args.synthetic_debug,
        seed=args.seed,
        epochs=args.epochs,
        mono_mode=args.mono_mode,
        mono_eps=args.eps,
        cells_filter=args.cells,
    )
