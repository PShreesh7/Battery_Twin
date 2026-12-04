"""
NASA PCoE Battery Dataset Loader.

- NASADataLoader parses REAL NASA Ames PCoE MATLAB (.mat) files from data/raw/nasa/
  (e.g., B0005.mat, B0006.mat, B0007.mat, B0018.mat) into the unified cycle-level schema.
  Handles nested MATLAB structs, filters strictly to discharge cycles, skips cycles with
  missing/NaN/zero capacity, logs dropped cycle counts and reasons, and computes SOH as
  capacity / first_valid_discharge_capacity.
- SyntheticNASADataLoader preserves access to the legacy synthetic CSV files moved to
  data/synthetic_demo/nasa/ strictly for offline UI demo and code smoke-testing.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import scipy.io
from src.utils.logger import setup_logger

logger = setup_logger("nasa_loader")


def _to_1d_float_array(val: Any) -> np.ndarray:
    if val is None:
        return np.array([], dtype=np.float64)
    try:
        arr = np.asarray(val, dtype=np.float64).reshape(-1)
        return arr[np.isfinite(arr)]
    except (TypeError, ValueError):
        return np.array([], dtype=np.float64)


def _get_field(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def parse_nasa_mat_file(mat_path: Union[str, Path], cell_id: Optional[str] = None) -> pd.DataFrame:
    """Parse an official NASA PCoE .mat file (e.g. B0005.mat) into the unified schema."""
    p = Path(mat_path)
    if not p.exists():
        raise FileNotFoundError(f"NASA .mat file not found at {p}")

    cid = cell_id or p.stem
    mat = scipy.io.loadmat(str(p), struct_as_record=False, squeeze_me=True)

    if cid in mat:
        cell_struct = mat[cid]
    else:
        candidates = [k for k in mat.keys() if not k.startswith("__")]
        if not candidates:
            raise ValueError(f"No battery struct found inside NASA .mat file: {p}")
        cell_struct = mat[candidates[0]]

    # Support nested wrapping if MATLAB saved a 1-element object array
    if isinstance(cell_struct, np.ndarray) and cell_struct.size == 1:
        cell_struct = cell_struct.item()

    cycles_raw = _get_field(cell_struct, "cycle", None)
    if cycles_raw is None:
        raise ValueError(f"NASA .mat struct in {p} missing '.cycle' field.")

    cycles_iter = np.atleast_1d(cycles_raw)
    records: List[Dict[str, float]] = []
    drop_stats: Dict[str, int] = {
        "total_raw_cycles": int(len(cycles_iter)),
        "dropped_non_discharge": 0,
        "dropped_missing_data": 0,
        "dropped_missing_or_zero_capacity": 0,
        "dropped_empty_signals": 0,
        "kept_discharge_cycles": 0,
    }

    discharge_idx = 0

    for cyc in cycles_iter:
        if isinstance(cyc, np.ndarray) and cyc.size == 1:
            cyc = cyc.item()

        cyc_type = str(_get_field(cyc, "type", "")).strip().lower()
        if cyc_type != "discharge":
            drop_stats["dropped_non_discharge"] += 1
            continue

        data = _get_field(cyc, "data", None)
        if data is None:
            drop_stats["dropped_missing_data"] += 1
            continue
        if isinstance(data, np.ndarray) and data.size == 1:
            data = data.item()

        cap_arr = _to_1d_float_array(_get_field(data, "Capacity", np.nan))
        if cap_arr.size == 0 or float(cap_arr[0]) <= 0.0:
            drop_stats["dropped_missing_or_zero_capacity"] += 1
            continue
        cap = float(cap_arr[0])

        v = _to_1d_float_array(_get_field(data, "Voltage_measured", []))
        c = _to_1d_float_array(_get_field(data, "Current_measured", []))
        temp = _to_1d_float_array(_get_field(data, "Temperature_measured", []))
        t = _to_1d_float_array(_get_field(data, "Time", []))

        if v.size == 0 or c.size == 0:
            drop_stats["dropped_empty_signals"] += 1
            continue

        amb_raw = _to_1d_float_array(_get_field(cyc, "ambient_temperature", 24.0))
        amb_temp = float(amb_raw[0]) if amb_raw.size > 0 else 24.0

        discharge_idx += 1
        discharge_time = float(t[-1] - t[0]) if t.size >= 2 else 0.0

        records.append({
            "cell_id": cid,
            "cycle": discharge_idx,
            "capacity": round(cap, 6),
            "soh": 0.0,
            "voltage_mean": round(float(np.mean(v)), 6),
            "voltage_max": round(float(np.max(v)), 6),
            "voltage_min": round(float(np.min(v)), 6),
            "voltage_std": round(float(np.std(v, ddof=1)) if v.size > 1 else 0.0, 6),
            "current_mean": round(float(np.mean(c)), 6),
            "current_max": round(float(np.max(c)), 6),
            "current_min": round(float(np.min(c)), 6),
            "current_std": round(float(np.std(c, ddof=1)) if c.size > 1 else 0.0, 6),
            "temp_mean": round(float(np.mean(temp)) if temp.size > 0 else amb_temp, 6),
            "temp_max": round(float(np.max(temp)) if temp.size > 0 else amb_temp, 6),
            "temp_min": round(float(np.min(temp)) if temp.size > 0 else amb_temp, 6),
            "temp_std": round(float(np.std(temp, ddof=1)) if temp.size > 1 else 0.0, 6),
            "discharge_time": round(max(0.0, discharge_time), 2),
            "ambient_temperature": round(amb_temp, 2),
        })

    drop_stats["kept_discharge_cycles"] = len(records)
    logger.info(
        f"NASA {cid} ({p.name}): total={drop_stats['total_raw_cycles']}, "
        f"kept_discharge={drop_stats['kept_discharge_cycles']}, "
        f"dropped_non_discharge={drop_stats['dropped_non_discharge']}, "
        f"dropped_missing_data={drop_stats['dropped_missing_data']}, "
        f"dropped_missing_or_zero_cap={drop_stats['dropped_missing_or_zero_capacity']}, "
        f"dropped_empty_signals={drop_stats['dropped_empty_signals']}"
    )

    if not records:
        raise ValueError(f"No valid discharge cycles extracted from NASA .mat file: {p}")

    df = pd.DataFrame(records)
    # SOH normalized by first valid discharge capacity of this cell
    q0 = float(df["capacity"].iloc[0])
    df["soh"] = (df["capacity"] / q0).round(6)
    df["dataset"] = "nasa_pcoe"
    df.attrs["provenance"] = "REAL"
    df.attrs["source_files"] = [str(p)]
    df.attrs["has_cell_temperature"] = True
    df.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
    df.attrs["first_valid_discharge_capacity"] = q0
    df.attrs["drop_stats"] = drop_stats
    return df


class NASADataLoader:
    """Real NASA PCoE Battery Dataset Loader reading .mat files from data/raw/nasa/."""

    DEFAULT_CELLS = ["B0005", "B0006", "B0007", "B0018"]

    def __init__(self, raw_dir: Union[str, Path] = "data/raw/nasa"):
        self.raw_dir = Path(raw_dir)

    def find_mat_file(self, cell_id: str) -> Optional[Path]:
        direct = self.raw_dir / f"{cell_id}.mat"
        if direct.exists():
            return direct
        nested = self.raw_dir / cell_id / f"{cell_id}.mat"
        if nested.exists():
            return nested
        return None

    def load_cell(self, cell_id: str) -> pd.DataFrame:
        """Load cycle-level dataset strictly from real NASA PCoE .mat file."""
        mat_path = self.find_mat_file(cell_id)
        if mat_path is None:
            raise FileNotFoundError(
                f"Real NASA .mat file for {cell_id} not found. "
                f"Expected {self.raw_dir / f'{cell_id}.mat'}. "
                "Do NOT use synthetic CSVs for research benchmarks; place official NASA PCoE .mat files in data/raw/nasa/."
            )
        logger.info(f"Parsing real NASA PCoE .mat file: {mat_path}")
        return parse_nasa_mat_file(mat_path, cell_id=cell_id)

    def load_all(self, cell_ids: Optional[List[str]] = None) -> pd.DataFrame:
        """Load multiple NASA cells and concatenate into a unified dataframe."""
        if cell_ids is None:
            cell_ids = list(self.DEFAULT_CELLS)
        dfs = [self.load_cell(cid) for cid in cell_ids]
        combined = pd.concat(dfs, ignore_index=True)
        combined.attrs["provenance"] = "REAL"
        combined.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
        combined.attrs["source_files"] = [f for d in dfs for f in d.attrs.get("source_files", [])]
        return combined


class SyntheticNASADataLoader:
    """Legacy Synthetic NASA-like CSV Loader reading from data/synthetic_demo/nasa/ (DEMO / DEBUG ONLY)."""

    DEFAULT_CELLS = ["B0005", "B0006", "B0007", "B0018"]

    def __init__(self, synthetic_dir: Union[str, Path] = "data/synthetic_demo/nasa"):
        self.raw_dir = Path(synthetic_dir)

    def load_cell(self, cell_id: str) -> pd.DataFrame:
        csv_path = self.raw_dir / f"{cell_id}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Synthetic NASA demo CSV not found at {csv_path}. Run scripts/generate_synthetic_demo.py if needed."
            )
        df = pd.read_csv(csv_path)
        df["dataset"] = "synthetic_nasa_demo"
        df.attrs["provenance"] = "SYNTHETIC"
        df.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
        df.attrs["source_files"] = [str(csv_path)]
        return df

    def load_all(self, cell_ids: Optional[List[str]] = None) -> pd.DataFrame:
        if cell_ids is None:
            cell_ids = list(self.DEFAULT_CELLS)
        dfs = [self.load_cell(cid) for cid in cell_ids]
        combined = pd.concat(dfs, ignore_index=True)
        combined.attrs["provenance"] = "SYNTHETIC"
        combined.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
        combined.attrs["source_files"] = [f for d in dfs for f in d.attrs.get("source_files", [])]
        return combined
