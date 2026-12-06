"""
CALCE CS2 Battery Dataset Loader.

- CALCEDataLoader parses REAL CALCE CS2 Arbin Excel workbooks (.xlsx / .xls) from data/raw/calce/
  for cells CS2_33 through CS2_38 (either data/raw/calce/<cell_id>/*.xlsx or
  data/raw/calce/<cell_id>.xlsx) into the unified cycle-level schema.
- Tolerantly maps Arbin sheet names (e.g. Channel_1-008 vs Statistics_1-008) and column variants,
  logs the exact mapping used per file, and fails loudly if any required column is missing.
- Detects duplicate workbooks (identical SHA-256) and overlapping/repeated Cycle_Index ranges
  across workbooks of the same cell, documenting them in results/data_checks/calce_duplicate_report.csv.
- Chronological ordering rule:
    1. Earliest valid Date_Time timestamp parsed inside the workbook;
    2. Timestamp parsed from filename (MM_DD_YY / MM_DD_YYYY / YYYY-MM-DD);
    3. Fallback earliest Test_Time(s) and lexicographical filename order.
- SOH definition: capacity / first_valid_discharge_capacity of that cell.
- SyntheticCALCEDataLoader preserves access to legacy synthetic CSVs in data/synthetic_demo/calce/
  strictly for offline UI demo and code smoke-testing.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from src.utils.logger import setup_logger

logger = setup_logger("calce_loader")

CHRONOLOGICAL_ORDER_RULE = (
    "1) Earliest valid Date_Time column timestamp inside workbook; "
    "2) Filename date token (MM_DD_YY / MM_DD_YYYY / YYYY-MM-DD); "
    "3) Earliest Test_Time(s) then filename lexicographical order."
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def _find_column(columns: List[str], candidates: List[str]) -> Optional[str]:
    norm_map = {_norm_col(c): c for c in columns}
    for cand in candidates:
        if cand in norm_map:
            return norm_map[cand]
    for norm_c, orig_c in norm_map.items():
        for cand in candidates:
            if cand in norm_c:
                return orig_c
    return None


def _extract_workbook_cycles(
    xlsx_path: Path,
) -> Tuple[Optional[pd.Timestamp], float, pd.DataFrame, List[Dict[str, Any]]]:
    """Read Arbin measurement sheets from a single CALCE .xlsx/.xls workbook.

    Fails loudly if no valid sheet contains all required columns:
        cycle (Cycle_Index), voltage (Voltage(V)), current (Current(A)),
        discharge_cap (Discharge_Capacity(Ah)), test_time (Test_Time(s)).
    """
    sheets = pd.read_excel(xlsx_path, sheet_name=None)
    frames: List[pd.DataFrame] = []
    mappings_used: List[Dict[str, Any]] = []
    earliest_ts: Optional[pd.Timestamp] = None
    min_test_time = float("inf")
    sheet_diagnostics: List[str] = []

    # Separate metadata / Statistics sheets from Channel data sheets
    non_info_sheets = [
        (sname, sdf)
        for sname, sdf in sheets.items()
        if str(sname).strip().lower() != "info" and sdf is not None and not sdf.empty
    ]
    channel_sheets = [
        (sname, sdf)
        for sname, sdf in non_info_sheets
        if "statistic" not in str(sname).strip().lower()
    ]
    target_sheets = channel_sheets if channel_sheets else non_info_sheets

    for sheet_name, sdf in target_sheets:
        cols = list(sdf.columns)
        col_cycle = _find_column(cols, ["cycleindex", "cycleno", "cycleid", "cycle"])
        col_volt = _find_column(cols, ["voltagev", "voltages", "voltage"])
        col_curr = _find_column(cols, ["currenta", "currents", "current"])
        col_dcap = _find_column(cols, ["dischargecapacityah", "dchgcapacityah", "dischargecapah", "dischargecapacity"])
        col_time = _find_column(cols, ["testtimes", "testtime"])
        col_temp = _find_column(cols, ["temperaturec", "auxtemperature1c", "celltempc", "temperature", "tempc"])
        col_dt = _find_column(cols, ["datetime", "timestamp", "date"])

        required_found = {
            "cycle": col_cycle,
            "voltage": col_volt,
            "current": col_curr,
            "discharge_cap": col_dcap,
            "test_time": col_time,
        }
        missing = [k for k, v in required_found.items() if v is None]
        if missing:
            sheet_diagnostics.append(f"sheet '{sheet_name}' missing {missing} (found columns: {cols})")
            continue

        mapping_record = {
            "file": str(xlsx_path),
            "sheet": str(sheet_name),
            "mapping": {**required_found, "temperature": col_temp, "datetime": col_dt},
        }
        mappings_used.append(mapping_record)
        logger.info(f"CALCE column mapping [{xlsx_path.name} / {sheet_name}]: {mapping_record['mapping']}")

        sub = pd.DataFrame({
            "cycle_raw": pd.to_numeric(sdf[col_cycle], errors="coerce"),
            "voltage": pd.to_numeric(sdf[col_volt], errors="coerce"),
            "current": pd.to_numeric(sdf[col_curr], errors="coerce"),
            "discharge_cap": pd.to_numeric(sdf[col_dcap], errors="coerce"),
            "test_time": pd.to_numeric(sdf[col_time], errors="coerce"),
            "temperature": pd.to_numeric(sdf[col_temp], errors="coerce") if col_temp else np.nan,
        }).dropna(subset=["cycle_raw", "voltage", "current", "discharge_cap", "test_time"])

        if not sub.empty:
            t_min_val = float(sub["test_time"].min())
            if np.isfinite(t_min_val) and t_min_val < min_test_time:
                min_test_time = t_min_val

        if col_dt is not None:
            parsed_dt = pd.to_datetime(sdf[col_dt], errors="coerce").dropna()
            if not parsed_dt.empty:
                ts_min = parsed_dt.min()
                if earliest_ts is None or ts_min < earliest_ts:
                    earliest_ts = ts_min

        if not sub.empty:
            frames.append(sub)

    if not frames:
        raise ValueError(
            f"CALCE workbook {xlsx_path} failed required column validation. "
            f"Expected cycle, voltage, current, discharge_cap, test_time. Details: {'; '.join(sheet_diagnostics) or 'no non-empty sheets found'}"
        )

    return earliest_ts, min_test_time, pd.concat(frames, ignore_index=True), mappings_used


def _date_sort_key(path: Path, earliest_ts: Optional[pd.Timestamp], min_test_time: float) -> Tuple[int, str, float, str]:
    if earliest_ts is not None and pd.notna(earliest_ts):
        return (0, earliest_ts.isoformat(), min_test_time, path.name)
    m_ymd = re.search(r"(\d{4})[_-](\d{1,2})[_-](\d{1,2})", path.stem)
    if m_ymd:
        y, mo, d = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return (1, f"{y:04d}-{mo:02d}-{d:02d}", min_test_time, path.name)
    m_mdy = re.search(r"(\d{1,2})[_-](\d{1,2})[_-](\d{2,4})", path.stem)
    if m_mdy:
        p1, p2, p3 = int(m_mdy.group(1)), int(m_mdy.group(2)), int(m_mdy.group(3))
        if p3 < 100:
            p3 += 2000
        if 1 <= p1 <= 12 and 1 <= p2 <= 31:
            return (1, f"{p3:04d}-{p1:02d}-{p2:02d}", min_test_time, path.name)
    t_ord = min_test_time if np.isfinite(min_test_time) else 0.0
    return (2, path.name, t_ord, path.name)


def _write_duplicate_report(report_rows: List[Dict[str, Any]], report_path: Path) -> None:
    report_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "cell_id", "event_type", "file_a", "range_a", "file_b", "range_b",
        "sha256", "order_rule", "action_taken", "kept", "reason",
    ]
    new_df = pd.DataFrame(report_rows, columns=cols) if report_rows else pd.DataFrame(columns=cols)
    if report_path.exists():
        try:
            prev_df = pd.read_csv(report_path)
            # Replace entries for cells present in this run while keeping other cells intact
            cells_now = set(new_df["cell_id"].unique()) if not new_df.empty else set()
            if cells_now and "cell_id" in prev_df.columns:
                prev_df = prev_df[~prev_df["cell_id"].isin(cells_now)]
            combined = pd.concat([prev_df, new_df], ignore_index=True)
        except Exception:
            combined = new_df
    else:
        combined = new_df
    combined.to_csv(report_path, index=False)


def parse_calce_xlsx_files(
    xlsx_paths: List[Path],
    cell_id: str,
    duplicate_report_path: Optional[Union[str, Path]] = "results/data_checks/calce_duplicate_report.csv",
) -> pd.DataFrame:
    """Parse one or more CALCE CS2 Arbin Excel workbooks for a single cell into the unified schema."""
    if not xlsx_paths:
        raise FileNotFoundError(f"No Excel files provided for CALCE cell {cell_id}")

    parsed_books = []
    all_mappings: List[Dict[str, Any]] = []
    for p in xlsx_paths:
        sha = _sha256_file(p)
        ts, min_tt, raw_df, maps = _extract_workbook_cycles(p)
        all_mappings.extend(maps)
        sort_k = _date_sort_key(p, ts, min_tt)
        parsed_books.append({
            "sort_key": sort_k,
            "path": p,
            "sha256": sha,
            "raw_df": raw_df,
            "cyc_min": int(raw_df["cycle_raw"].min()),
            "cyc_max": int(raw_df["cycle_raw"].max()),
        })

    parsed_books.sort(key=lambda item: item["sort_key"])

    # Detect exact SHA-256 duplicates and Cycle_Index overlaps
    seen_hashes: Dict[str, Path] = {}
    kept_books = []
    dup_events: List[Dict[str, Any]] = []

    for book in parsed_books:
        sha = book["sha256"]
        p = book["path"]
        if sha in seen_hashes:
            first_p = seen_hashes[sha]
            reason = f"Exact SHA-256 match ({sha[:12]}...) with earlier file {first_p.name}; skipped duplicate."
            logger.warning(f"CALCE {cell_id} duplicate workbook detected: {p.name} == {first_p.name}")
            dup_events.append({
                "cell_id": cell_id,
                "event_type": "EXACT_DUPLICATE_SHA256",
                "file_a": str(first_p),
                "range_a": f"{book['cyc_min']}..{book['cyc_max']}",
                "file_b": str(p),
                "range_b": f"{book['cyc_min']}..{book['cyc_max']}",
                "sha256": sha,
                "order_rule": CHRONOLOGICAL_ORDER_RULE,
                "action_taken": "SKIP_DUPLICATE_FILE",
                "kept": str(first_p),
                "reason": reason,
            })
            continue
        seen_hashes[sha] = p
        kept_books.append(book)

    # Check overlapping/repeated Cycle_Index ranges across chronologically kept workbooks
    for i in range(1, len(kept_books)):
        prev_b = kept_books[i - 1]
        curr_b = kept_books[i]
        if curr_b["cyc_min"] <= prev_b["cyc_max"]:
            reason = (
                f"{curr_b['path'].name} Cycle_Index [{curr_b['cyc_min']}..{curr_b['cyc_max']}] "
                f"overlaps/restarts relative to {prev_b['path'].name} [{prev_b['cyc_min']}..{prev_b['cyc_max']}]. "
                "Kept both chronological workbooks and assigned sequential global cycle indices."
            )
            logger.warning(f"CALCE {cell_id} cycle overlap/restart: {reason}")
            dup_events.append({
                "cell_id": cell_id,
                "event_type": "CYCLE_INDEX_OVERLAP_OR_RESET",
                "file_a": str(prev_b["path"]),
                "range_a": f"{prev_b['cyc_min']}..{prev_b['cyc_max']}",
                "file_b": str(curr_b["path"]),
                "range_b": f"{curr_b['cyc_min']}..{curr_b['cyc_max']}",
                "sha256": curr_b["sha256"],
                "order_rule": CHRONOLOGICAL_ORDER_RULE,
                "action_taken": "KEEP_BOTH_WITH_GLOBAL_OFFSET",
                "kept": f"{prev_b['path'].name} + {curr_b['path'].name}",
                "reason": reason,
            })

    if duplicate_report_path is not None:
        _write_duplicate_report(dup_events, Path(duplicate_report_path))

    records: List[Dict[str, float]] = []
    global_cycle = 0
    has_real_temp = False
    dropped_short_or_zero = 0

    for book in kept_books:
        book_df = book["raw_df"]
        for _, cyc_grp in book_df.groupby("cycle_raw", sort=True):
            dis = cyc_grp[cyc_grp["current"] < -0.02]
            if len(dis) < 3:
                dropped_short_or_zero += 1
                continue

            cap = float(dis["discharge_cap"].max() - dis["discharge_cap"].min())
            if not np.isfinite(cap) or cap <= 0.0:
                dropped_short_or_zero += 1
                continue

            v = dis["voltage"].to_numpy(dtype=np.float64)
            c = dis["current"].to_numpy(dtype=np.float64)
            v_span = float(np.max(v) - np.min(v))
            t_arr = dis["test_time"].to_numpy(dtype=np.float64)
            d_time = float(t_arr[-1] - t_arr[0]) if t_arr.size >= 2 else 0.0

            if v_span < 0.20 and d_time < 60.0:
                dropped_short_or_zero += 1
                continue

            temp_arr = dis["temperature"].dropna().to_numpy(dtype=np.float64)
            if temp_arr.size > 0:
                has_real_temp = True
                t_mean = float(np.mean(temp_arr))
                t_max = float(np.max(temp_arr))
                t_min = float(np.min(temp_arr))
                t_std = float(np.std(temp_arr, ddof=1)) if temp_arr.size > 1 else 0.0
                amb = 25.0
            else:
                t_mean, t_max, t_min, t_std, amb = 25.0, 25.0, 25.0, 0.0, 25.0

            global_cycle += 1
            records.append({
                "cell_id": cell_id,
                "cycle": global_cycle,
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
                "temp_mean": round(t_mean, 6),
                "temp_max": round(t_max, 6),
                "temp_min": round(t_min, 6),
                "temp_std": round(t_std, 6),
                "discharge_time": round(max(0.0, d_time), 2),
                "ambient_temperature": amb,
            })

    if not records:
        raise ValueError(f"No valid discharge cycles extracted from CALCE workbooks for {cell_id}")

    df = pd.DataFrame(records)
    # SOH normalized by first valid discharge capacity of this cell
    q0 = float(df["capacity"].iloc[0])
    df["soh"] = (df["capacity"] / q0).round(6)
    df["dataset"] = "calce_cs2"
    df.attrs["provenance"] = "REAL"
    df.attrs["source_files"] = [str(b["path"]) for b in kept_books]
    df.attrs["skipped_duplicate_files"] = [e["file_b"] for e in dup_events if e["event_type"] == "EXACT_DUPLICATE_SHA256"]
    df.attrs["duplicate_events"] = dup_events
    df.attrs["column_mappings"] = all_mappings
    df.attrs["has_cell_temperature"] = has_real_temp
    df.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
    df.attrs["first_valid_discharge_capacity"] = q0
    df.attrs["dropped_non_discharge_or_short_cycles"] = dropped_short_or_zero
    return df


_CALCE_CELL_CACHE: Dict[str, pd.DataFrame] = {}


def _has_calce_real_files(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        p.suffix.lower() in {".xlsx", ".xls"} and not p.name.startswith("~$")
        for p in directory.rglob("*")
        if p.is_file()
    )


def resolve_real_calce_dir(raw_dir: Union[str, Path] = "data/raw/calce") -> Path:
    """Resolve real CALCE directory, falling back to data/real_dataset/calce when data/raw/calce is empty."""
    p = Path(raw_dir)
    if _has_calce_real_files(p):
        return p
    default_raw = Path("data/raw/calce")
    alt_real = Path("data/real_dataset/calce")
    if p == default_raw and _has_calce_real_files(alt_real):
        return alt_real
    return p


class CALCEDataLoader:
    """Real CALCE CS2 Battery Dataset Loader reading .xlsx/.xls files from data/raw/calce/ or data/real_dataset/calce/."""

    SUPPORTED_CELLS = ["CS2_33", "CS2_34", "CS2_35", "CS2_36", "CS2_37", "CS2_38"]

    def __init__(
        self,
        raw_dir: Union[str, Path] = "data/raw/calce",
        duplicate_report_path: Optional[Union[str, Path]] = "results/data_checks/calce_duplicate_report.csv",
        cache_dir: Optional[Union[str, Path]] = "data/interim/calce_cache",
    ):
        self.raw_dir = resolve_real_calce_dir(raw_dir)
        self.duplicate_report_path = duplicate_report_path
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None

    def find_excel_files(self, cell_id: str) -> List[Path]:
        cell_dir = self.raw_dir / cell_id
        if cell_dir.is_dir():
            files = sorted(
                [p for p in cell_dir.rglob("*") if p.suffix.lower() in {".xlsx", ".xls"} and not p.name.startswith("~$")]
            )
            if files:
                return files

        direct_files = []
        for ext in (".xlsx", ".xls"):
            direct = self.raw_dir / f"{cell_id}{ext}"
            if direct.exists():
                direct_files.append(direct)
        if direct_files:
            return sorted(direct_files)

        prefixed = sorted(
            [
                p for p in self.raw_dir.glob(f"{cell_id}_*")
                if p.is_file() and p.suffix.lower() in {".xlsx", ".xls"} and not p.name.startswith("~$")
            ]
        )
        return prefixed

    @staticmethod
    def _fingerprint_files(files: List[Path]) -> str:
        h = hashlib.sha256()
        for p in files:
            h.update(f"{p.name}:{_sha256_file(p)}|".encode("utf-8"))
        return h.hexdigest()

    def load_cell(self, cell_id: str) -> pd.DataFrame:
        """Load cycle-level dataset strictly from real CALCE Excel files (with SHA-256 verified cache)."""
        files = self.find_excel_files(cell_id)
        if not files:
            raise FileNotFoundError(
                f"Real CALCE Excel files for {cell_id} not found. "
                f"Expected {self.raw_dir / cell_id / '*.xlsx'} or {self.raw_dir / f'{cell_id}.xlsx'}. "
                "Do NOT use synthetic CSVs for research benchmarks; place official CALCE CS2 .xlsx files in data/real_dataset/calce/ or data/raw/calce/."
            )

        use_cache = (self.cache_dir is not None) and ("fixtures" not in str(self.raw_dir).lower())
        fp = self._fingerprint_files(files) if use_cache else ""
        cache_key = f"{cell_id}_{fp[:16]}"

        if use_cache and cache_key in _CALCE_CELL_CACHE:
            df_cached = _CALCE_CELL_CACHE[cache_key].copy(deep=True)
            df_cached.attrs = dict(_CALCE_CELL_CACHE[cache_key].attrs)
            if self.duplicate_report_path is not None:
                _write_duplicate_report(df_cached.attrs.get("duplicate_events", []), Path(self.duplicate_report_path))
            return df_cached

        if use_cache:
            csv_cache = self.cache_dir / f"{cache_key}.csv"
            meta_cache = self.cache_dir / f"{cache_key}.json"
            if csv_cache.is_file() and meta_cache.is_file():
                logger.info(f"Loading SHA-256 verified CALCE cache for {cell_id}: {csv_cache}")
                df_cached = pd.read_csv(csv_cache)
                with open(meta_cache, "r", encoding="utf-8") as f:
                    meta_attrs = json.load(f)
                df_cached.attrs.update(meta_attrs)
                if self.duplicate_report_path is not None:
                    _write_duplicate_report(df_cached.attrs.get("duplicate_events", []), Path(self.duplicate_report_path))
                _CALCE_CELL_CACHE[cache_key] = df_cached
                return df_cached.copy(deep=True)

        logger.info(f"Parsing {len(files)} real CALCE Excel file(s) for {cell_id}...")
        df = parse_calce_xlsx_files(files, cell_id=cell_id, duplicate_report_path=self.duplicate_report_path)

        if use_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            csv_cache = self.cache_dir / f"{cache_key}.csv"
            meta_cache = self.cache_dir / f"{cache_key}.json"
            df.to_csv(csv_cache, index=False)
            meta_attrs = {
                "provenance": df.attrs.get("provenance", "REAL"),
                "source_files": df.attrs.get("source_files", []),
                "skipped_duplicate_files": df.attrs.get("skipped_duplicate_files", []),
                "duplicate_events": df.attrs.get("duplicate_events", []),
                "has_cell_temperature": bool(df.attrs.get("has_cell_temperature", False)),
                "soh_definition": df.attrs.get("soh_definition", "capacity / first_valid_discharge_capacity"),
                "first_valid_discharge_capacity": float(df.attrs.get("first_valid_discharge_capacity", df["capacity"].iloc[0])),
                "dropped_non_discharge_or_short_cycles": int(df.attrs.get("dropped_non_discharge_or_short_cycles", 0)),
                "fingerprint": fp,
            }
            with open(meta_cache, "w", encoding="utf-8") as f:
                json.dump(meta_attrs, f, indent=2)
            _CALCE_CELL_CACHE[cache_key] = df

        return df

    def load_all(self, cell_ids: Optional[List[str]] = None) -> pd.DataFrame:
        if cell_ids is None:
            cell_ids = list(self.SUPPORTED_CELLS)
        dfs = [self.load_cell(cid) for cid in cell_ids]
        combined = pd.concat(dfs, ignore_index=True)
        combined.attrs["provenance"] = "REAL"
        combined.attrs["soh_definition"] = "capacity / first_valid_discharge_capacity"
        combined.attrs["source_files"] = [f for d in dfs for f in d.attrs.get("source_files", [])]
        return combined


class SyntheticCALCEDataLoader:
    """Legacy Synthetic CALCE-like CSV Loader reading from data/synthetic_demo/calce/ (DEMO / DEBUG ONLY)."""

    DEFAULT_CELLS = ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]

    def __init__(self, synthetic_dir: Union[str, Path] = "data/synthetic_demo/calce"):
        self.raw_dir = Path(synthetic_dir)

    def load_cell(self, cell_id: str) -> pd.DataFrame:
        csv_path = self.raw_dir / f"{cell_id}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Synthetic CALCE demo CSV not found at {csv_path}. Run scripts/generate_synthetic_demo.py if needed."
            )
        df = pd.read_csv(csv_path)
        df["dataset"] = "synthetic_calce_demo"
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
