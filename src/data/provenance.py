"""
Data Provenance Verification & Run Manifest Module.

Ensures every experiment run records:
- dataset source ("REAL" vs "SYNTHETIC")
- exact source file paths, sizes, and SHA-256 hashes
- fixed RNG seed(s) and optional experiment metadata (eps, mono_mode, soh_definition, git commit, package versions)
- refusal to emit paper-facing metrics when using synthetic data
"""

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.data.nasa_loader import NASADataLoader, SyntheticNASADataLoader
from src.data.calce_loader import CALCEDataLoader, SyntheticCALCEDataLoader
from src.utils.logger import setup_logger

logger = setup_logger("provenance")


_SHA256_CACHE: Dict[Tuple[str, int, int], str] = {}


def compute_sha256(filepath: Path) -> str:
    st = filepath.stat()
    key = (str(filepath.resolve()), st.st_mtime_ns, st.st_size)
    if key in _SHA256_CACHE:
        return _SHA256_CACHE[key]
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    digest = h.hexdigest()
    _SHA256_CACHE[key] = digest
    return digest


def get_git_commit() -> str:
    try:
        res = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    except Exception:
        return "unknown"


def get_package_versions() -> Dict[str, str]:
    import sys
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for pkg in ("torch", "numpy", "pandas", "scipy", "sklearn", "matplotlib", "openpyxl", "streamlit", "fastapi"):
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            versions[pkg] = "not_installed"
    return versions


def check_real_datasets_available(
    nasa_dir: str = "data/raw/nasa",
    calce_dir: str = "data/raw/calce",
    nasa_cells: Optional[List[str]] = None,
    calce_cells: Optional[List[str]] = None,
) -> Tuple[bool, Dict[str, List[str]]]:
    """Check whether real NASA (.mat or meta.csv+discharge.csv) and CALCE (.xlsx/.xls) files exist."""
    nasa_loader = NASADataLoader(nasa_dir)
    calce_loader = CALCEDataLoader(calce_dir)
    n_cells = nasa_cells if nasa_cells is not None else NASADataLoader.DEFAULT_CELLS
    c_cells = calce_cells if calce_cells is not None else CALCEDataLoader.SUPPORTED_CELLS

    found_nasa = [c for c in n_cells if len(nasa_loader.find_source_files(c)) > 0]
    found_calce = [c for c in c_cells if len(calce_loader.find_excel_files(c)) > 0]
    missing_nasa = [c for c in n_cells if c not in found_nasa]
    missing_calce = [c for c in c_cells if c not in found_calce]

    all_ready = (len(missing_nasa) == 0) and (len(missing_calce) == 0)
    return all_ready, {
        "found_nasa": found_nasa,
        "missing_nasa": missing_nasa,
        "found_calce": found_calce,
        "missing_calce": missing_calce,
    }


def load_verified_dataset_cells(
    allow_synthetic_debug: bool = False,
    nasa_dir: str = "data/raw/nasa",
    calce_dir: str = "data/raw/calce",
    nasa_cells: Optional[List[str]] = None,
    calce_cells: Optional[List[str]] = None,
    cells_filter: Optional[List[str]] = None,
    calce_duplicate_report_path: Optional[str] = "results/data_checks/calce_duplicate_report.csv",
) -> Tuple[str, Dict[str, Tuple[str, pd.DataFrame]], List[Dict[str, Any]]]:
    """Load battery cells with strict provenance verification."""
    nasa_loader = NASADataLoader(nasa_dir)
    calce_loader = CALCEDataLoader(calce_dir, duplicate_report_path=calce_duplicate_report_path)

    if cells_filter is not None:
        n_target = [c for c in cells_filter if c.startswith("B0")]
        c_target = [c for c in cells_filter if not c.startswith("B0")]
    else:
        n_target = nasa_cells if nasa_cells is not None else NASADataLoader.DEFAULT_CELLS
        c_target = calce_cells if calce_cells is not None else CALCEDataLoader.SUPPORTED_CELLS

    has_real_nasa = (len(n_target) == 0) or any(len(nasa_loader.find_source_files(c)) > 0 for c in n_target)
    has_real_calce = (len(c_target) == 0) or any(len(calce_loader.find_excel_files(c)) > 0 for c in c_target)
    any_real_present = any(len(nasa_loader.find_source_files(c)) > 0 for c in n_target) or any(
        len(calce_loader.find_excel_files(c)) > 0 for c in c_target
    )

    if any_real_present and has_real_nasa and has_real_calce:
        provenance = "REAL"
        cells_map: Dict[str, Tuple[str, pd.DataFrame]] = {}
        file_records: List[Dict[str, Any]] = []

        for cid in n_target:
            src_files = nasa_loader.find_source_files(cid)
            if not src_files:
                logger.warning(f"Real NASA file missing for {cid}; skipping.")
                continue
            df = nasa_loader.load_cell(cid)
            cells_map[cid] = ("nasa", df)
            for sp in src_files:
                file_records.append({
                    "cell_id": cid,
                    "dataset": "nasa",
                    "path": str(sp),
                    "size_bytes": sp.stat().st_size,
                    "sha256": compute_sha256(sp),
                    "num_cycles": int(len(df)),
                    "first_valid_discharge_capacity": float(df["capacity"].iloc[0]),
                })

        for cid in c_target:
            xl_files = calce_loader.find_excel_files(cid)
            if not xl_files:
                logger.warning(f"Real CALCE Excel files missing for {cid}; skipping.")
                continue
            df = calce_loader.load_cell(cid)
            cells_map[cid] = ("calce", df)
            for xp in xl_files:
                file_records.append({
                    "cell_id": cid,
                    "dataset": "calce",
                    "path": str(xp),
                    "size_bytes": xp.stat().st_size,
                    "sha256": compute_sha256(xp),
                    "num_cycles": int(len(df)),
                    "first_valid_discharge_capacity": float(df["capacity"].iloc[0]),
                })

        return provenance, cells_map, file_records

    if not allow_synthetic_debug:
        raise RuntimeError(
            "DATA PROVENANCE GUARD TRIGGERED: Real NASA (.mat) and CALCE (.xlsx) files were not found in "
            f"'{nasa_dir}' and '{calce_dir}'. Refusing to produce paper-facing metrics from synthetic demo CSVs. "
            "Place real raw files in data/raw/, or pass --synthetic-debug / --dry-run to verify code mechanics "
            "with outputs strictly labeled SYNTHETIC_DEBUG_ONLY_."
        )

    logger.warning(
        "[SYNTHETIC_DEBUG_ONLY] Real data unavailable; loading synthetic demo CSVs from data/synthetic_demo/ "
        "strictly for code verification."
    )
    syn_nasa = SyntheticNASADataLoader("data/synthetic_demo/nasa")
    syn_calce = SyntheticCALCEDataLoader("data/synthetic_demo/calce")

    cells_map = {}
    file_records = []

    syn_n_avail = [c for c in n_target if (syn_nasa.raw_dir / f"{c}.csv").exists()]
    syn_c_avail = [c for c in c_target if (syn_calce.raw_dir / f"{c}.csv").exists()]

    for cid in syn_n_avail:
        df = syn_nasa.load_cell(cid)
        csv_p = syn_nasa.raw_dir / f"{cid}.csv"
        cells_map[cid] = ("nasa", df)
        file_records.append({
            "cell_id": cid,
            "dataset": "nasa_synthetic_demo",
            "path": str(csv_p),
            "size_bytes": csv_p.stat().st_size,
            "sha256": compute_sha256(csv_p),
            "num_cycles": int(len(df)),
            "first_valid_discharge_capacity": float(df["capacity"].iloc[0]),
        })

    for cid in syn_c_avail:
        df = syn_calce.load_cell(cid)
        csv_p = syn_calce.raw_dir / f"{cid}.csv"
        cells_map[cid] = ("calce", df)
        file_records.append({
            "cell_id": cid,
            "dataset": "calce_synthetic_demo",
            "path": str(csv_p),
            "size_bytes": csv_p.stat().st_size,
            "sha256": compute_sha256(csv_p),
            "num_cycles": int(len(df)),
            "first_valid_discharge_capacity": float(df["capacity"].iloc[0]),
        })

    return "SYNTHETIC", cells_map, file_records


def write_provenance_manifest(
    run_name: str,
    provenance: str,
    seed: Any,
    file_records: List[Dict[str, Any]],
    outputs: List[str],
    out_dir: str = "results/metrics",
    notes: str = "",
    extra_metadata: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write a JSON manifest recording provenance, file SHA-256 hashes, seed(s), and outputs."""
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    prefix = "SYNTHETIC_DEBUG_ONLY_" if provenance != "REAL" else ""
    manifest_path = out_path_dir / f"{prefix}{run_name}_manifest.json"

    payload: Dict[str, Any] = {
        "run_name": run_name,
        "dataset_provenance": provenance,
        "paper_eligible": provenance == "REAL",
        "soh_definition": "capacity / first_valid_discharge_capacity",
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": get_git_commit(),
        "package_versions": get_package_versions(),
        "notes": notes,
        "input_files": file_records,
        "generated_outputs": outputs,
    }
    if extra_metadata:
        payload.update(extra_metadata)

    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    logger.info(f"Wrote provenance manifest ({provenance}) to {manifest_path}")
    return manifest_path
