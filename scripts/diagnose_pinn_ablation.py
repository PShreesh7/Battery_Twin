"""
Phase 2 & Phase 3: PINN Loss Bug Diagnosis and 4-Configuration Ablation Runner.

Diagnoses and compares:
  - CURRENT formulation (coupled loss.py skipping mono when alpha==0, shuffled batches,
    z-scored cycles passed to PowerLawModel clamping t < 1.0)
  - FIXED formulation (decoupled L_data + alpha*L_phys + beta*L_mono, unshuffled
    chronological batches sorted by raw cycle with consecutive pairs dt==1, unscaled
    raw cycle index passed to physics equations, SOH-normalized monotonicity via q0)

Trains and evaluates the 4 fixed-weight configurations:
  (1) alpha=0.0, beta=0.0
  (2) alpha=0.2, beta=0.0
  (3) alpha=0.0, beta=0.05
  (4) alpha=0.2, beta=0.05

Reports RMSE, MAE, paper Eq. 6 PPV (%) at both --eps (default 1e-3) and 0.0 on
0-1 normalized SOH (capacity / first_valid_discharge_capacity), validation-calibrated
90% split conformal coverage (Cov90), and heuristic Plausibility_Score (kept separate).

Refuses to emit paper-facing outputs from synthetic data unless --synthetic-debug is set,
which labels every generated file and figure SYNTHETIC_DEBUG_ONLY_*.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.provenance import load_verified_dataset_cells, write_provenance_manifest
from src.data.unified_dataset import BatterySequenceDataset, prepare_temporal_splits
from src.evaluation.metrics import compute_regression_metrics, ppv_violation_details
from src.evaluation.physics_checks import PhysicalPlausibilityEngine
from src.features.extractor import FeatureExtractor
from src.models.pinn_lstm import PINNBatteryLSTM
from src.physics.fitting import select_best_physics_equation
from src.training.trainer import BatteryModelTrainer
from src.uncertainty.calibration import evaluate_uncertainty_calibration
from src.uncertainty.conformal import SplitConformalPredictor
from src.utils.logger import setup_logger
from src.utils.seed import set_seed

logger = setup_logger("diagnose_pinn_ablation")

CONFIGS_4 = [
    (0.0, 0.0),
    (0.2, 0.0),
    (0.0, 0.05),
    (0.2, 0.05),
]


def _grad_norm(loss_tensor: torch.Tensor, params: List[torch.Tensor]) -> float:
    if not loss_tensor.requires_grad:
        return 0.0
    grads = torch.autograd.grad(loss_tensor, params, retain_graph=True, allow_unused=True)
    sq_sum = sum(float(torch.sum(g.detach() ** 2).item()) for g in grads if g is not None)
    return float(np.sqrt(sq_sum))


def measure_bug_telemetry(
    cells_map: Dict[str, Tuple[str, pd.DataFrame]],
    seed: int = 42,
    mono_mode: str = "consecutive_pred",
    eps: float = 1e-3,
) -> Dict[str, Any]:
    """Quantify bugs (a), (b), (c) and gradient/loss magnitudes on representative NASA & CALCE cells."""
    extractor = FeatureExtractor()
    feature_cols = FeatureExtractor.DEFAULT_FEATURE_COLS

    clamped_total, clamped_samples = 0, 0
    nonconsec_total, batch_pairs_total = 0, 0

    for _, (_, df) in cells_map.items():
        df_feat = extractor.extract_features(df)
        splits = prepare_temporal_splits(df_feat, feature_cols, target_col="capacity", seq_length=5)
        tr_ds = BatterySequenceDataset(*splits["train"])
        # Bug (c): fraction of z-scored cycles < 1.0 (clamped by PowerLawModel)
        c_scaled = tr_ds.cycles.numpy().reshape(-1)
        clamped_total += int(np.sum(c_scaled < 1.0))
        clamped_samples += int(len(c_scaled))

        # Bug (b): fraction of adjacent shuffled batch pairs where raw dt != 1
        set_seed(seed)
        c_std = float(splits["scaler"].stds.get("cycle", 1.0))
        c_mean = float(splits["scaler"].means.get("cycle", 0.0))
        shuf_loader = DataLoader(tr_ds, batch_size=16, shuffle=True)
        for _, _, c_b, _ in shuf_loader:
            t_raw = np.round(c_b.numpy().reshape(-1) * c_std + c_mean).astype(int)
            if len(t_raw) > 1:
                dts = np.diff(t_raw)
                nonconsec_total += int(np.sum(dts != 1))
                batch_pairs_total += int(len(dts))

    # Gradient & loss magnitudes on B0005 (or first cell) under CURRENT vs FIXED (alpha=0.2, beta=0.05)
    grad_stats: Dict[str, Any] = {}
    sample_cid = "B0005" if "B0005" in cells_map else list(cells_map.keys())[0]
    df_feat = extractor.extract_features(cells_map[sample_cid][1])
    splits = prepare_temporal_splits(df_feat, feature_cols, target_col="capacity", seq_length=5)
    scaler = splits["scaler"]
    raw_tr = splits["raw_splits"][0]
    best_eq, phys_params, _ = select_best_physics_equation(
        raw_tr["cycle"].values, raw_tr["capacity"].values, float(raw_tr["capacity"].iloc[0])
    )
    c_mean = float(scaler.means.get("cycle", 0.0))
    c_std = float(scaler.stds.get("cycle", 1.0))
    tr_ds = BatterySequenceDataset(*splits["train"])

    for mode_name, is_fixed in [("current_coupled", False), ("fixed_decoupled", True)]:
        set_seed(seed)
        if is_fixed:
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
                mono_eps=eps,
                normalize_soh=True,
            )
            loader = DataLoader(tr_ds, batch_size=16, shuffle=False)
        else:
            model = PINNBatteryLSTM(
                input_size=len(feature_cols),
                hidden_size=64,
                num_layers=2,
                dropout=0.2,
                equation_name=best_eq,
                physics_params=phys_params,
                lambda_physics=0.2,
                gamma_monotonicity=0.25,  # 0.2 * 0.25 = 0.05
                decoupled=False,
            )
            loader = DataLoader(tr_ds, batch_size=16, shuffle=True)

        opt = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        params_list = [p for p in model.parameters() if p.requires_grad]
        recs: Dict[str, List[float]] = {
            "l_data": [], "l_res": [], "l_mono": [],
            "g_data": [], "g_phys_w": [], "g_mono_w": [],
        }
        model.train()
        for _ in range(10):
            for X_b, y_b, c_b, q0_b in loader:
                opt.zero_grad()
                y_pred = model(X_b)
                l_data = nn.MSELoss()(y_pred, y_b)
                q0_arg = q0_b if is_fixed else None
                l_res, l_mono = model.criterion.physics_residual.compute_terms(
                    c_b, y_pred, y_true=y_b, q0=q0_arg
                )
                l_phys_w = 0.2 * l_res
                l_mono_w = 0.05 * l_mono
                recs["l_data"].append(float(l_data.item()))
                recs["l_res"].append(float(l_res.item()))
                recs["l_mono"].append(float(l_mono.item()))
                recs["g_data"].append(_grad_norm(l_data, params_list))
                recs["g_phys_w"].append(_grad_norm(l_phys_w, params_list))
                recs["g_mono_w"].append(_grad_norm(l_mono_w, params_list))
                loss_tot, _, _, _ = model.compute_loss(y_pred, y_b, c_b, q0=q0_arg)
                loss_tot.backward()
                opt.step()

        grad_stats[mode_name] = {k: round(float(np.mean(v)), 6) for k, v in recs.items()}

    return {
        "mono_mode": mono_mode,
        "eps": eps,
        "bug_a_skipped_when_alpha_zero": True,
        "bug_b_shuffled_nonconsecutive_pair_fraction": round(nonconsec_total / max(1, batch_pairs_total), 4),
        "bug_b_nonconsecutive_pairs": nonconsec_total,
        "bug_b_total_pairs": batch_pairs_total,
        "bug_c_zscored_cycle_clamped_fraction": round(clamped_total / max(1, clamped_samples), 4),
        "bug_c_clamped_samples": clamped_total,
        "bug_c_total_samples": clamped_samples,
        "sample_cell_gradient_diagnostics_alpha0.2_beta0.05": grad_stats,
    }


def run_ablation_suite(
    cells_map: Dict[str, Tuple[str, pd.DataFrame]],
    fixed_formulation: bool,
    seed: int = 42,
    epochs: int = 100,
    mono_mode: str = "consecutive_pred",
    eps: float = 1e-3,
    provenance: str = "UNKNOWN",
    tmp_dir: str = "artifacts/ablation_tmp",
) -> pd.DataFrame:
    extractor = FeatureExtractor()
    plausibility = PhysicalPlausibilityEngine()
    feature_cols = FeatureExtractor.DEFAULT_FEATURE_COLS
    seq_length = 5

    mode_tag = "fixed" if fixed_formulation else "current"
    rows: List[Dict[str, Any]] = []

    for cid, (dname, df) in cells_map.items():
        df_feat = extractor.extract_features(df)
        splits = prepare_temporal_splits(df_feat, feature_cols, target_col="capacity", seq_length=seq_length)
        scaler = splits["scaler"]
        raw_tr = splits["raw_splits"][0]
        raw_te = splits["raw_splits"][2]

        # Canonical SOH normalization: capacity / first_valid_discharge_capacity
        q0_cell = float(df["capacity"].iloc[0])
        q0_fit = float(raw_tr["capacity"].iloc[0])
        best_eq, phys_params, _ = select_best_physics_equation(
            raw_tr["cycle"].values, raw_tr["capacity"].values, q0_initial=q0_fit
        )
        c_mean = float(scaler.means.get("cycle", 0.0))
        c_std = float(scaler.stds.get("cycle", 1.0))

        train_ds = BatterySequenceDataset(*splits["train"])
        val_ds = BatterySequenceDataset(*splits["val"])
        test_ds = BatterySequenceDataset(*splits["test"])
        y_true = raw_te["capacity"].values[seq_length - 1 :]
        test_cycles = raw_te["cycle"].values[seq_length - 1 :]

        for alpha, beta in CONFIGS_4:
            set_seed(seed)
            train_loader = DataLoader(train_ds, batch_size=16, shuffle=(not fixed_formulation))
            val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
            test_loader = DataLoader(test_ds, batch_size=16, shuffle=False)

            if fixed_formulation:
                model = PINNBatteryLSTM(
                    input_size=len(feature_cols),
                    hidden_size=64,
                    num_layers=2,
                    dropout=0.2,
                    equation_name=best_eq,
                    physics_params=phys_params,
                    decoupled=True,
                    alpha_physics=alpha,
                    beta_monotonicity=beta,
                    unscale_cycles=True,
                    cycle_mean=c_mean,
                    cycle_std=c_std,
                    sort_cycles=True,
                    consecutive_only=True,
                    mono_mode=mono_mode,
                    mono_eps=eps,
                    normalize_soh=True,
                )
                is_pinn_flag = True
            else:
                # Legacy coupled formulation maps lambda_physics = alpha, gamma = beta / alpha
                gamma_legacy = (beta / alpha) if alpha > 0 else 0.0
                model = PINNBatteryLSTM(
                    input_size=len(feature_cols),
                    hidden_size=64,
                    num_layers=2,
                    dropout=0.2,
                    equation_name=best_eq,
                    physics_params=phys_params,
                    lambda_physics=alpha,
                    gamma_monotonicity=gamma_legacy,
                    decoupled=False,
                )
                is_pinn_flag = alpha > 0

            trainer = BatteryModelTrainer(
                model=model,
                experiment_id=f"ABL_{mode_tag}_{cid}_a{alpha}_b{beta}_s{seed}",
                output_dir=f"{tmp_dir}/{mode_tag}/s{seed}/{cid}_a{alpha}_b{beta}",
                is_pinn=is_pinn_flag,
                epochs=epochs,
                patience=25,
                seed=seed,
            )
            trainer.fit(train_loader, val_loader)
            model.eval()

            preds, val_preds, val_trues = [], [], []
            with torch.no_grad():
                for X_b, y_b, _, _ in val_loader:
                    val_preds.extend(model(X_b).squeeze(-1).numpy())
                    val_trues.extend(y_b.squeeze(-1).numpy())
                for X_b, _, _, _ in test_loader:
                    preds.extend(model(X_b).squeeze(-1).numpy())

            y_pred = np.array(preds, dtype=np.float64)
            y_val_arr = np.array(val_trues, dtype=np.float64)
            yhat_val_arr = np.array(val_preds, dtype=np.float64)

            m = compute_regression_metrics(y_true, y_pred)

            # Paper Eq. 6 PPV violation rate on 0-1 normalized SOH (capacity / q0_cell)
            soh_pred = y_pred / q0_cell
            ppv_eps_res = ppv_violation_details({cid: (test_cycles, soh_pred)}, eps=eps)
            ppv_zero_res = ppv_violation_details({cid: (test_cycles, soh_pred)}, eps=0.0)

            # Secondary heuristic Plausibility_Score (never called PPV)
            plaus = plausibility.evaluate_plausibility(y_pred, cid)

            # 90% split conformal coverage calibrated on 15% val split
            cov90 = float("nan")
            if len(y_val_arr) > 0:
                cp90 = SplitConformalPredictor(alpha=0.10)
                cp90.fit(y_val_arr, yhat_val_arr)
                lo90, hi90 = cp90.predict_intervals(y_pred)
                cov90 = evaluate_uncertainty_calibration(y_true, lo90, hi90, nominal_confidence=0.90)["picp_empirical_coverage"]

            rows.append({
                "Formulation": mode_tag.upper(),
                "Dataset": dname.upper(),
                "Cell": cid,
                "alpha": alpha,
                "beta": beta,
                "Config": f"a={alpha}, b={beta}",
                "RMSE": round(m["rmse"], 4),
                "MAE": round(m["mae"], 4),
                "PPV_eps (%)": round(ppv_eps_res["ppv_pct"], 2),
                "PPV_eps0 (%)": round(ppv_zero_res["ppv_pct"], 2),
                "Cov90 (%)": round(cov90, 2) if np.isfinite(cov90) else float("nan"),
                "Plausibility_Score": plaus["plausibility_score"],
                "eps": eps,
                "mono_mode": mono_mode if fixed_formulation else "legacy_coupled",
                "soh_q0": round(q0_cell, 6),
                "Seed": seed,
                "Provenance": provenance,
            })

    return pd.DataFrame(rows)


def _format_summary_and_latex(
    df_cur: pd.DataFrame,
    df_fix: pd.DataFrame,
    out_dir: Path,
    prefix: str,
    eps: float,
    mono_mode: str,
) -> Tuple[pd.DataFrame, Path]:
    df_all = pd.concat([df_cur, df_fix], ignore_index=True)
    grp_cols = ["Formulation", "Dataset", "alpha", "beta", "Config"]
    agg = df_all.groupby(grp_cols, as_index=False).agg(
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
    agg["eps"] = eps
    agg["mono_mode"] = mono_mode
    for c in ["RMSE_mean", "RMSE_std", "MAE_mean", "MAE_std"]:
        agg[c] = agg[c].round(4)
    for c in ["PPV_eps_mean", "PPV_eps_std", "PPV_eps0_mean", "PPV_eps0_std", "Cov90_mean", "Cov90_std", "Plaus_mean"]:
        agg[c] = agg[c].round(2)

    summary_csv = out_dir / f"{prefix}ablation_4config_summary.csv"
    agg.to_csv(summary_csv, index=False)

    tag_tex = "SYNTHETIC\\_DEBUG\\_ONLY" if prefix else "Verified Real Data"
    lines = [
        f"% {prefix}4-Configuration Ablation Summary (Eq. 6 PPV_eps with eps={eps}, mono_mode={mono_mode})",
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Ablation of Physics Residual ($\\alpha$) and Monotonicity ($\\beta$) Weights ($\\varepsilon={eps}$, mode={mono_mode}, {tag_tex})}}",
        "\\begin{tabular}{llccccccc}",
        "\\hline",
        "Form. & Dataset & $(\\alpha, \\beta)$ & RMSE & MAE & $\\mathrm{PPV}_{\\varepsilon}$ (\\%) & $\\mathrm{PPV}_{0}$ (\\%) & Cov90 (\\%) & Plaus. \\\\",
        "\\hline",
    ]
    for _, r in agg.iterrows():
        lines.append(
            f"{r['Formulation']} & {r['Dataset']} & ({r['alpha']}, {r['beta']}) & "
            f"{r['RMSE_mean']:.4f}$\\pm${r['RMSE_std']:.4f} & {r['MAE_mean']:.4f}$\\pm${r['MAE_std']:.4f} & "
            f"{r['PPV_eps_mean']:.2f} & {r['PPV_eps0_mean']:.2f} & {r['Cov90_mean']:.1f} & {r['Plaus_mean']:.1f} \\\\"
        )
    lines.extend(["\\hline", "\\end{tabular}", "\\end{table}"])

    tex_path = out_dir / f"{prefix}ablation_4config_table.tex"
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return agg, tex_path


def run_phase2_and_phase3(
    allow_synthetic_debug: bool = False,
    seed: int = 42,
    epochs: int = 100,
    mono_mode: str = "consecutive_pred",
    eps: float = 1e-3,
    cells_filter: Optional[List[str]] = None,
    out_dir: str = "results/metrics",
    fig_dir: str = "results/figures/ablation",
    tmp_dir: str = "artifacts/ablation_tmp",
) -> Dict[str, Any]:
    set_seed(seed)
    provenance, cells_map, file_records = load_verified_dataset_cells(
        allow_synthetic_debug=allow_synthetic_debug,
        cells_filter=cells_filter,
    )
    prefix = "SYNTHETIC_DEBUG_ONLY_" if provenance != "REAL" else ""

    diag = measure_bug_telemetry(cells_map, seed=seed, mono_mode=mono_mode, eps=eps)
    df_cur = run_ablation_suite(
        cells_map,
        fixed_formulation=False,
        seed=seed,
        epochs=epochs,
        mono_mode=mono_mode,
        eps=eps,
        provenance=provenance,
        tmp_dir=tmp_dir,
    )
    df_fix = run_ablation_suite(
        cells_map,
        fixed_formulation=True,
        seed=seed,
        epochs=epochs,
        mono_mode=mono_mode,
        eps=eps,
        provenance=provenance,
        tmp_dir=tmp_dir,
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cur_csv = out_path / f"{prefix}ablation_current_formulation.csv"
    fix_csv = out_path / f"{prefix}ablation_fixed_formulation.csv"
    diag_json = out_path / f"{prefix}bug_diagnosis.json"

    df_cur.to_csv(cur_csv, index=False)
    df_fix.to_csv(fix_csv, index=False)
    agg_df, tex_path = _format_summary_and_latex(df_cur, df_fix, out_path, prefix, eps=eps, mono_mode=mono_mode)

    with open(diag_json, "w", encoding="utf-8") as f:
        json.dump(
            {"provenance": provenance, "seed": seed, "mono_mode": mono_mode, "eps": eps, "diagnosis": diag},
            f,
            indent=2,
        )

    fig_root = Path(fig_dir)
    fig_root.mkdir(parents=True, exist_ok=True)
    fig_path = fig_root / f"{prefix}ablation_diagnosis.png"

    datasets_present = [d for d in ["NASA", "CALCE"] if d in agg_df["Dataset"].unique()]
    plt.figure(figsize=(5.5 * max(1, len(datasets_present)), 5), dpi=300)
    for idx, dset in enumerate(datasets_present, 1):
        plt.subplot(1, len(datasets_present), idx)
        sub_c = (
            agg_df[(agg_df["Formulation"] == "CURRENT") & (agg_df["Dataset"] == dset)]
            .set_index(["alpha", "beta"])
            .reindex(CONFIGS_4)
        )
        sub_f = (
            agg_df[(agg_df["Formulation"] == "FIXED") & (agg_df["Dataset"] == dset)]
            .set_index(["alpha", "beta"])
            .reindex(CONFIGS_4)
        )
        x = np.arange(len(CONFIGS_4))
        w = 0.35
        plt.bar(x - w / 2, sub_c["PPV_eps_mean"].values, w, label="Current (Coupled/Shuffled)", color="#D97706")
        plt.bar(x + w / 2, sub_f["PPV_eps_mean"].values, w, label=f"Fixed ({mono_mode})", color="#087F8C")
        plt.xticks(x, [f"({a},{b})" for a, b in CONFIGS_4], fontsize=9)
        plt.ylabel(f"Eq. 6 PPV Violation Rate (%, eps={eps})")
        plt.title(f"{dset} Eq. 6 PPV{' [SYNTHETIC_DEBUG_ONLY]' if prefix else ''}")
        plt.legend(fontsize=8)
        plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(fig_path)
    plt.close()

    write_provenance_manifest(
        run_name="ablation_diagnosis",
        provenance=provenance,
        seed=seed,
        file_records=file_records,
        outputs=[str(cur_csv), str(fix_csv), str(diag_json), str(tex_path), str(fig_path)],
        out_dir=out_dir,
        notes=f"Phase 2 bug diagnosis & Phase 3 4-config ablation (mono_mode={mono_mode}, eps={eps}).",
        extra_metadata={"mono_mode": mono_mode, "eps": eps},
    )
    return {
        "provenance": provenance,
        "mono_mode": mono_mode,
        "eps": eps,
        "diagnosis": diag,
        "current_df": df_cur,
        "fixed_df": df_fix,
        "summary_df": agg_df,
        "summary": agg_df.to_dict(orient="records"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 2 Bug Diagnosis & Phase 3 4-Config Ablation")
    parser.add_argument("--synthetic-debug", action="store_true", help="Allow running on synthetic demo CSVs (SYNTHETIC_DEBUG_ONLY outputs)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--mono-mode", choices=["consecutive_pred", "prev_true"], default="consecutive_pred")
    parser.add_argument("--eps", type=float, default=1e-3)
    parser.add_argument("--cells", nargs="+", default=None, help="Optional subset of cell IDs")
    args = parser.parse_args()
    run_phase2_and_phase3(
        allow_synthetic_debug=args.synthetic_debug,
        seed=args.seed,
        epochs=args.epochs,
        mono_mode=args.mono_mode,
        eps=args.eps,
        cells_filter=args.cells,
    )
