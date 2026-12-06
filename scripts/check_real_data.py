"""
Real-Data Integrity, Provenance, & Plausibility Scanner (Task 3).

Scans data/raw/ for the 4 NASA (.mat) and 6 CALCE (CS2_33..CS2_38 .xlsx/.xls) cells,
computes SHA-256 hashes, parses cycle counts, logs CALCE duplicate/overlap diagnostics
to results/data_checks/calce_duplicate_report.csv, saves a capacity-vs-cycle plot per
cell, flags implausible curves without auto-fixing them, and prints PASS or FAIL.

Pass --synthetic-debug ONLY for dry-run pipeline verification against data/synthetic_demo/;
all outputs are then prefixed SYNTHETIC_DEBUG_ONLY_.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.nasa_loader import NASADataLoader, SyntheticNASADataLoader
from src.data.calce_loader import CALCEDataLoader, SyntheticCALCEDataLoader
from src.data.provenance import compute_sha256
from src.utils.logger import setup_logger

logger = setup_logger("check_real_data")

EXPECTED_NASA = ["B0005", "B0006", "B0007", "B0018"]
EXPECTED_CALCE = ["CS2_33", "CS2_34", "CS2_35", "CS2_36", "CS2_37", "CS2_38"]
ALL_EXPECTED_CELLS = EXPECTED_NASA + EXPECTED_CALCE


def _check_curve_flags(df, cell_id: str, dataset_name: str) -> List[str]:
    flags: List[str] = []
    caps = df["capacity"].to_numpy(dtype=np.float64)
    q0 = float(caps[0])
    n = len(caps)

    if dataset_name == "nasa" and (n < 80 or n > 300):
        flags.append(f"Cycle count {n} outside typical NASA PCoE range [80, 300].")
    if dataset_name == "calce" and (n < 300 or n > 1500):
        flags.append(f"Cycle count {n} outside typical CALCE CS2 range [300, 1500].")

    if np.any(caps <= 0.05):
        flags.append(f"Non-positive or near-zero capacity detected ({int(np.sum(caps <= 0.05))} cycles <= 0.05 Ah).")

    diffs = np.diff(caps)
    sharp_inc = np.where(diffs > max(0.15, 0.08 * q0))[0]
    if len(sharp_inc) > 0:
        flags.append(
            f"Sharp non-monotonic capacity jump (> {max(0.15, 0.08 * q0):.3f} Ah) at cycle transition(s) "
            f"{[int(df['cycle'].iloc[i]) for i in sharp_inc[:5]]}."
        )
    return flags


def run_check_real_data(
    cells: Optional[List[str]] = None,
    nasa_dir: str = "data/raw/nasa",
    calce_dir: str = "data/raw/calce",
    out_dir: str = "results/data_checks",
    synthetic_debug: bool = False,
) -> Dict[str, Any]:
    target_cells = cells or list(ALL_EXPECTED_CELLS)
    out_path_dir = Path(out_dir)
    out_path_dir.mkdir(parents=True, exist_ok=True)
    prefix = "SYNTHETIC_DEBUG_ONLY_" if synthetic_debug else ""

    nasa_loader = SyntheticNASADataLoader("data/synthetic_demo/nasa") if synthetic_debug else NASADataLoader(nasa_dir)
    calce_dup_csv = out_path_dir / f"{prefix}calce_duplicate_report.csv"
    calce_loader = (
        SyntheticCALCEDataLoader("data/synthetic_demo/calce")
        if synthetic_debug
        else CALCEDataLoader(calce_dir, duplicate_report_path=calce_dup_csv)
    )

    found_records: List[Dict[str, Any]] = []
    missing_cells: List[str] = []
    parse_errors: List[Dict[str, str]] = []
    curve_flags: Dict[str, List[str]] = {}

    for cid in target_cells:
        dname = "nasa" if cid.startswith("B0") else "calce"
        try:
            if synthetic_debug:
                csv_p = Path(f"data/synthetic_demo/{dname}/{cid}.csv")
                if not csv_p.exists():
                    missing_cells.append(cid)
                    continue
                files_for_cell = [csv_p]
                df = nasa_loader.load_cell(cid) if dname == "nasa" else calce_loader.load_cell(cid)
            else:
                if dname == "nasa":
                    src_files = nasa_loader.find_source_files(cid)
                    if not src_files:
                        missing_cells.append(cid)
                        continue
                    files_for_cell = src_files
                    df = nasa_loader.load_cell(cid)
                else:
                    xl_files = calce_loader.find_excel_files(cid)
                    if not xl_files:
                        missing_cells.append(cid)
                        continue
                    files_for_cell = xl_files
                    df = calce_loader.load_cell(cid)

            file_hashes = [
                {
                    "path": str(fp),
                    "size_bytes": fp.stat().st_size,
                    "sha256": compute_sha256(fp),
                }
                for fp in files_for_cell
            ]
            flags = _check_curve_flags(df, cid, dname)
            if flags:
                curve_flags[cid] = flags

            # Save per-cell capacity-vs-cycle diagnostic plot
            fig_p = out_path_dir / f"{prefix}{cid}_capacity.png"
            plt.figure(figsize=(7.5, 4.2), dpi=300)
            plt.plot(df["cycle"], df["capacity"], color="#087F8C", linewidth=1.8, label=f"{cid} Capacity")
            q0 = float(df["capacity"].iloc[0])
            plt.axhline(q0 * 0.80, color="#C63D4F", linestyle="--", linewidth=1.2, label=f"80% Threshold ({q0*0.8:.3f} Ah)")
            plt.xlabel("Discharge Cycle")
            plt.ylabel("Capacity (Ah)")
            plt.title(f"{cid} ({dname.upper()}) — {len(df)} Cycles{' [SYNTHETIC_DEBUG_ONLY]' if synthetic_debug else ''}")
            plt.grid(True, linestyle=":", alpha=0.6)
            plt.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(fig_p)
            plt.close()

            found_records.append({
                "cell_id": cid,
                "dataset": dname.upper(),
                "cycles": int(len(df)),
                "first_valid_capacity_ah": round(q0, 4),
                "final_capacity_ah": round(float(df["capacity"].iloc[-1]), 4),
                "final_soh": round(float(df["soh"].iloc[-1]), 4),
                "files": file_hashes,
                "plot_path": str(fig_p),
                "implausibility_flags": flags,
            })
        except Exception as exc:
            parse_errors.append({"cell_id": cid, "error": str(exc)})

    passed = (len(missing_cells) == 0) and (len(parse_errors) == 0) and (len(found_records) > 0)
    status = "PASS" if passed else "FAIL"

    report = {
        "status": status,
        "provenance": "SYNTHETIC_DEBUG_ONLY" if synthetic_debug else "REAL",
        "expected_cells": target_cells,
        "found_count": len(found_records),
        "missing_cells": missing_cells,
        "parse_errors": parse_errors,
        "cells": found_records,
        "curve_flags": curve_flags,
        "calce_duplicate_report": str(calce_dup_csv) if calce_dup_csv.exists() else None,
    }

    rep_path = out_path_dir / f"{prefix}real_data_check_report.json"
    with open(rep_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("============================================================")
    print(f"REAL DATA CHECK: {status} (provenance={report['provenance']})")
    print(f"Found cells ({len(found_records)}/{len(target_cells)}): {[r['cell_id'] for r in found_records]}")
    if missing_cells:
        print(f"Missing cells: {missing_cells}")
    if parse_errors:
        print(f"Parse errors: {parse_errors}")
    if curve_flags:
        print(f"Implausibility flags (review needed, not auto-fixed): {curve_flags}")
    print(f"Report written to: {rep_path}")
    print("============================================================")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify real NASA (.mat) and CALCE (.xlsx) files in data/raw/")
    parser.add_argument("--cells", nargs="+", default=None, help="Subset of cell IDs to check")
    parser.add_argument("--synthetic-debug", action="store_true", help="Scan data/synthetic_demo/ instead (dry-run only; labels SYNTHETIC_DEBUG_ONLY_)")
    args = parser.parse_args()
    rep = run_check_real_data(cells=args.cells, synthetic_debug=args.synthetic_debug)
    sys.exit(0 if rep["status"] == "PASS" else 1)
