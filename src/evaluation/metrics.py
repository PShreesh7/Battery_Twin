import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error
from typing import Any, Dict, Iterable, Mapping, Sequence, Tuple, Union


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard regression performance metrics."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)

    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    mae = float(mean_absolute_error(y_t, y_p))

    denom = np.where(np.abs(y_t) < 1e-6, 1e-6, np.abs(y_t))
    mape = float(np.mean(np.abs((y_t - y_p) / denom)) * 100.0)

    ss_res = np.sum((y_t - y_p) ** 2)
    ss_tot = np.sum((y_t - np.mean(y_t)) ** 2)
    r2 = float(1.0 - (ss_res / (ss_tot + 1e-8)))

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
    }


def _extract_sorted_soh(
    cell_id: str,
    cell_data: Union[
        Tuple[Sequence[Union[int, float]], Sequence[float]],
        Mapping[str, Sequence[float]],
        pd.DataFrame,
    ],
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract (cycles, soh_preds) for a single cell and sort strictly by cycle index.

    SOH values must be on a 0-1 scale (capacity / first_valid_discharge_capacity).
    Bare sequences without explicit cycle indices are rejected so shuffled inputs
    cannot silently bypass cycle ordering.
    """
    if isinstance(cell_data, pd.DataFrame):
        if "cycle" not in cell_data.columns:
            raise ValueError(f"Cell {cell_id}: DataFrame missing required 'cycle' column for PPV.")
        soh_col = "soh_pred" if "soh_pred" in cell_data.columns else "soh"
        if soh_col not in cell_data.columns:
            raise ValueError(f"Cell {cell_id}: DataFrame missing 'soh_pred' or 'soh' column for PPV.")
        cycles = np.asarray(cell_data["cycle"].values, dtype=np.float64)
        soh = np.asarray(cell_data[soh_col].values, dtype=np.float64)
    elif isinstance(cell_data, Mapping):
        if "cycles" not in cell_data and "cycle" not in cell_data:
            raise ValueError(f"Cell {cell_id}: mapping must contain 'cycles' or 'cycle'.")
        c_key = "cycles" if "cycles" in cell_data else "cycle"
        s_key = "soh_pred" if "soh_pred" in cell_data else ("soh" if "soh" in cell_data else "preds")
        if s_key not in cell_data:
            raise ValueError(f"Cell {cell_id}: mapping must contain 'soh' or 'soh_pred'.")
        cycles = np.asarray(cell_data[c_key], dtype=np.float64)
        soh = np.asarray(cell_data[s_key], dtype=np.float64)
    elif isinstance(cell_data, (tuple, list)) and len(cell_data) == 2:
        cycles = np.asarray(cell_data[0], dtype=np.float64)
        soh = np.asarray(cell_data[1], dtype=np.float64)
    else:
        raise TypeError(
            f"Cell {cell_id}: preds_by_cell values must be (cycles, soh_preds), "
            "a dict with 'cycles'/'soh', or a DataFrame with 'cycle'/'soh'."
        )

    if cycles.ndim != 1 or soh.ndim != 1 or len(cycles) != len(soh):
        raise ValueError(f"Cell {cell_id}: cycles and SOH arrays must be 1D of equal length.")

    if len(cycles) > 0:
        order = np.argsort(cycles, kind="mergesort")
        cycles = cycles[order]
        soh = soh[order]

    return cycles, soh


def ppv_violation_details(
    preds_by_cell: Mapping[str, Any],
    eps: float,
) -> Dict[str, Any]:
    """Compute paper Eq. 6 Physical Plausibility Violation rate (PPV) with diagnostics.

    Paper Eq. 6:
        PPV = (1/M) * sum_{j=1..M} [ (1/(N_j - 1)) * sum_{k=1..N_j - 1} 1( SOH_hat_j(k+1) - SOH_hat_j(k) > eps ) ]

    Args:
        preds_by_cell: Mapping {cell_id: (cycles, soh_preds)} where SOH is on a 0-1 scale
            (predicted_capacity / initial_cell_capacity). Predictions are sorted by cycle
            index before differencing.
        eps: Required threshold in SOH (0-1) units (no silent default).

    Returns:
        Dict with ppv_fraction (0-1), ppv_pct (0-100), eps, unit description, and per-cell breakdown.
    """
    if eps is None:
        raise ValueError("eps must be provided explicitly (no silent default).")
    eps_val = float(eps)
    if eps_val < 0.0:
        raise ValueError(f"eps must be non-negative, got {eps_val}")
    if not isinstance(preds_by_cell, Mapping) or len(preds_by_cell) == 0:
        raise ValueError("preds_by_cell must be a non-empty mapping of cell_id -> (cycles, soh_preds).")

    per_cell: Dict[str, Dict[str, Any]] = {}
    cell_rates = []

    for cid, cdata in preds_by_cell.items():
        cycles, soh = _extract_sorted_soh(cid, cdata)
        if len(soh) < 2:
            raise ValueError(f"Cell {cid}: at least 2 predictions are required to compute PPV.")
        deltas = soh[1:] - soh[:-1]
        violations = int(np.sum(deltas > eps_val))
        n_trans = int(len(deltas))
        rate = float(violations / n_trans)
        cell_rates.append(rate)
        per_cell[cid] = {
            "n_points": int(len(soh)),
            "n_transitions": n_trans,
            "violations": violations,
            "ppv_fraction": rate,
            "ppv_pct": round(rate * 100.0, 4),
            "sorted_cycle_start": float(cycles[0]),
            "sorted_cycle_end": float(cycles[-1]),
        }

    mean_rate = float(np.mean(cell_rates))
    return {
        "ppv_fraction": mean_rate,
        "ppv_pct": round(mean_rate * 100.0, 4),
        "eps": eps_val,
        "unit": "SOH fraction on 0-1 scale (capacity / first_valid_discharge_capacity)",
        "num_cells": len(per_cell),
        "per_cell": per_cell,
    }


def ppv_violation_rate(
    preds_by_cell: Mapping[str, Any],
    eps: float,
) -> float:
    """Compute paper Eq. 6 Physical Plausibility Violation rate (0-1 fraction, lower is better).

    Args:
        preds_by_cell: Mapping {cell_id: (cycles, soh_preds)} on a 0-1 SOH scale.
        eps: Required non-negative SOH tolerance in 0-1 units (no default value).
    """
    return ppv_violation_details(preds_by_cell, eps)["ppv_fraction"]
