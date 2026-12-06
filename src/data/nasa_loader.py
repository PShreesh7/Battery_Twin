"""
NASA PCoE Battery Dataset Loader.

- NASADataLoader parses REAL NASA Ames PCoE MATLAB (.mat) files or official CSV archive
  exports (meta.csv + discharge.csv) from data/raw/nasa/ or data/real_dataset/nasa/
  (e.g., B0005, B0006, B0007, B0018) into the unified cycle-level schema.
  Handles nested MATLAB structs and CSV cycle records, filters strictly to discharge cycles,
  skips cycles with missing/NaN/zero capacity, logs dropped cycle counts and reasons, and
  computes SOH as capacity / first_valid_discharge_capacity.
- SyntheticNASADataLoader preserves access to the legacy synthetic CSV files moved to
  data/synthetic_demo/nasa/ strictly for offline UI demo and code smoke-testing.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
import scipy.io
from src.utils.logger import setup_logger

logger = setup_logger("nasa_loader")

_NASA_CSV_CACHE: Dict[Tuple[str, int, int, int, int], Tuple[pd.DataFrame, pd.DataFrame, set]] = {}


def _has_nasa_real_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    if any(directory.glob("B0*.mat")) or any(directory.glob("B0*/B0*.mat")):
        return True
    return (directory / "meta.csv").is_file() and (directory / "discharge.csv").is_file()


def resolve_real_nasa_dir(raw_dir: Union[str, Path] = "data/raw/nasa") -> Path:
    """Resolve the real NASA dataset directory, falling back to data/real_dataset/nasa when data/raw/nasa is empty."""
    p = Path(raw_dir)
    if _has_nasa_real_files(p):
        return p
    default_raw = Path("data/raw/nasa")
    alt_real = Path("data/real_dataset/nasa")
    if p == default_raw and _has_nasa_real_files(alt_real):
        return alt_real
    return p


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
        records.append(_build_cycle_record(cid, discharge_idx, cap, v, c, temp, t, amb_temp))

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

    return _finalize_nasa_dataframe(records, [str(p)], drop_stats)


def _build_cycle_record(
    cid: str,
    discharge_idx: int,
    cap: float,
    v: np.ndarray,
    c: np.ndarray,
    temp: np.ndarray,
    t: np.ndarray,
    amb_temp: float,
) -> Dict[str, Any]:
    discharge_time = float(t[-1] - t[0]) if t.size >= 2 else 0.0
    return {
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
    }


def _finalize_nasa_dataframe(
    records: List[Dict[str, Any]],
    source_files: List[str],
    drop_stats: Dict[str, int],
) -> pd.DataFrame:
    df = pd.DataFrame(records)
    # SOH normalized by first valid discharge capacity of this cell
    q0 = float(df["capacity"].iloc[0])
    df["soh"] = (df["capacity"] / q0).round(6)
    df["dataset"] = "nasa_pcoe"
    df.attrs["provenance"] = "REAL"
    df.attrs["source_files"] = source_files
    df.attrs["has_cell_temperature"] = True
    df.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
    df.attrs["first_valid_discharge_capacity"] = q0
    df.attrs["drop_stats"] = drop_stats
    return df


def _load_nasa_csv_archive_tables(nasa_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, set]:
    meta_csv = nasa_dir / "meta.csv"
    dis_csv = nasa_dir / "discharge.csv"
    m_st = meta_csv.stat()
    d_st = dis_csv.stat()
    key = (str(nasa_dir.resolve()), m_st.st_mtime_ns, m_st.st_size, d_st.st_mtime_ns, d_st.st_size)
    if key not in _NASA_CSV_CACHE:
        meta_df = pd.read_csv(
            meta_csv,
            usecols=["battery_id", "cycle_id", "cycle_type", "ambient_temperature", "capacity_ah"],
        )
        dis_df = pd.read_csv(
            dis_csv,
            usecols=[
                "battery_id",
                "cycle_id",
                "elapsed_seconds",
                "voltage_measured",
                "current_measured",
                "temperature_measured",
            ],
        )
        avail_cells = set(meta_df["battery_id"].dropna().astype(str).unique()).intersection(
            set(dis_df["battery_id"].dropna().astype(str).unique())
        )
        _NASA_CSV_CACHE[key] = (meta_df, dis_df, avail_cells)
    return _NASA_CSV_CACHE[key]


def parse_nasa_csv_archive(nasa_dir: Union[str, Path], cell_id: str) -> pd.DataFrame:
    """Parse real NASA PCoE archive exported as meta.csv + discharge.csv into the unified schema."""
    root = Path(nasa_dir)
    meta_csv = root / "meta.csv"
    dis_csv = root / "discharge.csv"
    if not meta_csv.is_file() or not dis_csv.is_file():
        raise FileNotFoundError(f"NASA CSV archive files (meta.csv, discharge.csv) not found in {root}")

    meta_df, dis_df, _ = _load_nasa_csv_archive_tables(root)
    cell_meta = meta_df[meta_df["battery_id"].astype(str) == cell_id].sort_values("cycle_id")
    if cell_meta.empty:
        raise ValueError(f"Cell {cell_id} not found in {meta_csv}")

    cell_dis = dis_df[dis_df["battery_id"].astype(str) == cell_id]
    dis_groups = {int(cid_val): grp for cid_val, grp in cell_dis.groupby("cycle_id", sort=False)}

    records: List[Dict[str, Any]] = []
    drop_stats: Dict[str, int] = {
        "total_raw_cycles": int(len(cell_meta)),
        "dropped_non_discharge": 0,
        "dropped_missing_data": 0,
        "dropped_missing_or_zero_capacity": 0,
        "dropped_empty_signals": 0,
        "kept_discharge_cycles": 0,
    }
    discharge_idx = 0

    for row in cell_meta.itertuples(index=False):
        if str(row.cycle_type).strip().lower() != "discharge":
            drop_stats["dropped_non_discharge"] += 1
            continue
        cap_val = pd.to_numeric(row.capacity_ah, errors="coerce")
        if not np.isfinite(cap_val) or float(cap_val) <= 0.0:
            drop_stats["dropped_missing_or_zero_capacity"] += 1
            continue
        grp = dis_groups.get(int(row.cycle_id))
        if grp is None or grp.empty:
            drop_stats["dropped_missing_data"] += 1
            continue

        v = _to_1d_float_array(grp["voltage_measured"].to_numpy())
        c = _to_1d_float_array(grp["current_measured"].to_numpy())
        temp = _to_1d_float_array(grp["temperature_measured"].to_numpy())
        t = _to_1d_float_array(grp["elapsed_seconds"].to_numpy())
        if v.size == 0 or c.size == 0:
            drop_stats["dropped_empty_signals"] += 1
            continue

        amb_val = pd.to_numeric(row.ambient_temperature, errors="coerce")
        amb_temp = float(amb_val) if np.isfinite(amb_val) else 24.0
        discharge_idx += 1
        records.append(_build_cycle_record(cell_id, discharge_idx, float(cap_val), v, c, temp, t, amb_temp))

    drop_stats["kept_discharge_cycles"] = len(records)
    logger.info(
        f"NASA {cell_id} (CSV archive): total={drop_stats['total_raw_cycles']}, "
        f"kept_discharge={drop_stats['kept_discharge_cycles']}, "
        f"dropped_non_discharge={drop_stats['dropped_non_discharge']}, "
        f"dropped_missing_data={drop_stats['dropped_missing_data']}, "
        f"dropped_missing_or_zero_cap={drop_stats['dropped_missing_or_zero_capacity']}, "
        f"dropped_empty_signals={drop_stats['dropped_empty_signals']}"
    )
    if not records:
        raise ValueError(f"No valid discharge cycles extracted from NASA CSV archive for {cell_id}")

    return _finalize_nasa_dataframe(records, [str(meta_csv), str(dis_csv)], drop_stats)


class NASADataLoader:
    """Real NASA PCoE Battery Dataset Loader reading .mat files or meta.csv + discharge.csv."""

    DEFAULT_CELLS = ["B0005", "B0006", "B0007", "B0018"]

    def __init__(self, raw_dir: Union[str, Path] = "data/raw/nasa"):
        self.raw_dir = resolve_real_nasa_dir(raw_dir)

    def find_mat_file(self, cell_id: str) -> Optional[Path]:
        direct = self.raw_dir / f"{cell_id}.mat"
        if direct.exists():
            return direct
        nested = self.raw_dir / cell_id / f"{cell_id}.mat"
        if nested.exists():
            return nested
        return None

    def find_source_files(self, cell_id: str) -> List[Path]:
        """Return real source file paths (.mat or CSV archive) for cell_id, or empty list if absent."""
        mat_path = self.find_mat_file(cell_id)
        if mat_path is not None:
            return [mat_path]
        meta_csv = self.raw_dir / "meta.csv"
        dis_csv = self.raw_dir / "discharge.csv"
        if meta_csv.is_file() and dis_csv.is_file():
            _, _, avail_cells = _load_nasa_csv_archive_tables(self.raw_dir)
            if cell_id in avail_cells:
                return [meta_csv, dis_csv]
        return []

    def load_cell(self, cell_id: str) -> pd.DataFrame:
        """Load cycle-level dataset strictly from real NASA PCoE .mat or CSV archive."""
        mat_path = self.find_mat_file(cell_id)
        if mat_path is not None:
            logger.info(f"Parsing real NASA PCoE .mat file: {mat_path}")
            return parse_nasa_mat_file(mat_path, cell_id=cell_id)

        meta_csv = self.raw_dir / "meta.csv"
        dis_csv = self.raw_dir / "discharge.csv"
        if meta_csv.is_file() and dis_csv.is_file():
            logger.info(f"Parsing real NASA PCoE CSV archive for {cell_id}: {self.raw_dir}")
            return parse_nasa_csv_archive(self.raw_dir, cell_id=cell_id)

        raise FileNotFoundError(
            f"Real NASA data for {cell_id} not found in {self.raw_dir}. "
            f"Expected {self.raw_dir / f'{cell_id}.mat'} or meta.csv + discharge.csv. "
            "Do NOT use synthetic CSVs for research benchmarks; place official NASA PCoE files in data/real_dataset/nasa/ or data/raw/nasa/."
        )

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
