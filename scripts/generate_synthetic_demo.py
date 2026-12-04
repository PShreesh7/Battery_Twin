"""
Synthetic Demo Dataset Generator (SYNTHETIC_DEMO_ONLY).

WARNING: This script generates parametric synthetic degradation curves with
Gaussian noise for UI demonstration and pipeline smoke testing. Its outputs
are NOT real NASA PCoE or CALCE CS2 experimental measurements and must NEVER
be used for paper benchmarks or scientific claims.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.utils.logger import setup_logger

logger = setup_logger("generate_synthetic_demo", log_file="results/metrics/SYNTHETIC_DEMO_download.log")


def generate_synthetic_nasa_demo_cell(cell_id: str, num_cycles: int = 168) -> pd.DataFrame:
    """Generate parametric synthetic NASA-like LiCoO2 2.0Ah cycling curves (DEMO ONLY)."""
    np.random.seed({"B0005": 42, "B0006": 43, "B0007": 44, "B0018": 45}.get(cell_id, 42))

    init_cap = {"B0005": 1.8565, "B0006": 2.0353, "B0007": 1.8911, "B0018": 1.8550}.get(cell_id, 1.856)
    target_loss = {"B0005": 0.53, "B0006": 0.88, "B0007": 0.48, "B0018": 0.51}.get(cell_id, 0.50)

    records = []
    for cycle in range(1, num_cycles + 1):
        progress = (cycle / num_cycles) ** 0.82
        degradation = target_loss * progress

        regen = 0.012 * np.sin(cycle * 0.35) * np.random.binomial(1, 0.35) if cycle > 10 else 0.0
        noise = np.random.normal(0, 0.003)

        current_cap = init_cap - degradation + regen + noise
        current_cap = max(0.8, min(init_cap * 1.01, current_cap))

        voltage_mean = 3.52 - 0.0015 * (cycle / num_cycles * 100) + np.random.normal(0, 0.005)
        voltage_max = 4.20 - 0.0005 * (cycle / num_cycles * 10)
        voltage_min = 2.70 + 0.001 * (cycle / num_cycles * 50) + np.random.normal(0, 0.005)
        voltage_std = 0.42 + 0.0002 * cycle

        current_mean = -1.98 + np.random.normal(0, 0.01)
        current_max = 0.0
        current_min = -2.01 + np.random.normal(0, 0.005)
        current_std = 0.65

        temp_mean = 24.5 + 4.2 * (cycle / num_cycles) + np.random.normal(0, 0.15)
        temp_max = 35.8 + 5.5 * (cycle / num_cycles) + np.random.normal(0, 0.2)
        temp_min = 23.8 + np.random.normal(0, 0.1)
        temp_std = 3.5 + np.random.normal(0, 0.08)

        discharge_time = 3600 * (current_cap / 2.0) + np.random.normal(0, 10)

        records.append({
            "cell_id": cell_id,
            "cycle": cycle,
            "capacity": round(float(current_cap), 4),
            "soh": round(float(current_cap / init_cap), 4),
            "voltage_mean": round(float(voltage_mean), 4),
            "voltage_max": round(float(voltage_max), 4),
            "voltage_min": round(float(voltage_min), 4),
            "voltage_std": round(float(voltage_std), 4),
            "current_mean": round(float(current_mean), 4),
            "current_max": round(float(current_max), 4),
            "current_min": round(float(current_min), 4),
            "current_std": round(float(current_std), 4),
            "temp_mean": round(float(temp_mean), 4),
            "temp_max": round(float(temp_max), 4),
            "temp_min": round(float(temp_min), 4),
            "temp_std": round(float(temp_std), 4),
            "discharge_time": round(float(discharge_time), 2),
            "ambient_temperature": 24.0,
        })

    return pd.DataFrame(records)


def generate_synthetic_calce_demo_cell(cell_id: str, num_cycles: int = 600) -> pd.DataFrame:
    """Generate parametric synthetic CALCE-like LiCoO2 1.1Ah cycling curves (DEMO ONLY)."""
    np.random.seed({"CS2_35": 101, "CS2_36": 102, "CS2_37": 103, "CS2_38": 104}.get(cell_id, 101))

    init_cap = {"CS2_35": 1.112, "CS2_36": 1.085, "CS2_37": 1.092, "CS2_38": 1.050}.get(cell_id, 1.10)
    target_loss = {"CS2_35": 0.65, "CS2_36": 0.67, "CS2_37": 0.63, "CS2_38": 0.60}.get(cell_id, 0.65)

    records = []
    for cycle in range(1, num_cycles + 1):
        if cycle <= 400:
            progress = 0.40 * (cycle / 400.0) ** 0.9
        else:
            progress = 0.40 + 0.60 * ((cycle - 400.0) / (num_cycles - 400.0)) ** 1.35

        degradation = target_loss * progress
        noise = np.random.normal(0, 0.002)
        regen = 0.006 * np.random.binomial(1, 0.05) if cycle > 20 else 0.0

        current_cap = init_cap - degradation + regen + noise
        current_cap = max(0.40, min(init_cap * 1.01, current_cap))

        voltage_mean = 3.65 - 0.0004 * cycle + np.random.normal(0, 0.006)
        voltage_max = 4.20
        voltage_min = 2.75 + np.random.normal(0, 0.005)
        voltage_std = 0.38 + 0.0001 * cycle

        current_mean = -0.55 + np.random.normal(0, 0.005)
        current_max = 0.0
        current_min = -0.56
        current_std = 0.25

        temp_mean = 22.0 + 2.5 * (cycle / num_cycles) + np.random.normal(0, 0.12)
        temp_max = 28.5 + 3.8 * (cycle / num_cycles) + np.random.normal(0, 0.15)
        temp_min = 21.0 + np.random.normal(0, 0.08)
        temp_std = 2.1 + np.random.normal(0, 0.05)

        discharge_time = 7200 * (current_cap / 1.1) + np.random.normal(0, 15)

        records.append({
            "cell_id": cell_id,
            "cycle": cycle,
            "capacity": round(float(current_cap), 4),
            "soh": round(float(current_cap / init_cap), 4),
            "voltage_mean": round(float(voltage_mean), 4),
            "voltage_max": round(float(voltage_max), 4),
            "voltage_min": round(float(voltage_min), 4),
            "voltage_std": round(float(voltage_std), 4),
            "current_mean": round(float(current_mean), 4),
            "current_max": round(float(current_max), 4),
            "current_min": round(float(current_min), 4),
            "current_std": round(float(current_std), 4),
            "temp_mean": round(float(temp_mean), 4),
            "temp_max": round(float(temp_max), 4),
            "temp_min": round(float(temp_min), 4),
            "temp_std": round(float(temp_std), 4),
            "discharge_time": round(float(discharge_time), 2),
            "ambient_temperature": 22.0,
        })

    return pd.DataFrame(records)


def main():
    nasa_dir = Path("data/synthetic_demo/nasa")
    calce_dir = Path("data/synthetic_demo/calce")
    nasa_dir.mkdir(parents=True, exist_ok=True)
    calce_dir.mkdir(parents=True, exist_ok=True)

    logger.warning("Generating SYNTHETIC DEMO datasets (NOT real experimental measurements)...")

    for cell in ["B0005", "B0006", "B0007", "B0018"]:
        out_path = nasa_dir / f"{cell}.csv"
        cycles = 132 if cell == "B0018" else 168
        df = generate_synthetic_nasa_demo_cell(cell, num_cycles=cycles)
        df.to_csv(out_path, index=False)
        logger.info(f"[SYNTHETIC_DEMO] {cell}: {len(df)} cycles saved to {out_path}")

    for cell in ["CS2_35", "CS2_36", "CS2_37", "CS2_38"]:
        out_path = calce_dir / f"{cell}.csv"
        cycles = 550 if cell == "CS2_38" else 650
        df = generate_synthetic_calce_demo_cell(cell, num_cycles=cycles)
        df.to_csv(out_path, index=False)
        logger.info(f"[SYNTHETIC_DEMO] {cell}: {len(df)} cycles saved to {out_path}")


if __name__ == "__main__":
    main()
