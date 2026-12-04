import pytest
import pandas as pd
from pathlib import Path
from src.data.nasa_loader import parse_nasa_mat_file
from src.data.calce_loader import parse_calce_xlsx_files, CALCEDataLoader

FIXTURES_DIR = Path("tests/fixtures")


def test_parse_tiny_nasa_mat_fixture():
    mat_path = FIXTURES_DIR / "TEST_FIXTURE_nasa_tiny.mat"
    df = parse_nasa_mat_file(mat_path, cell_id="B9999")
    # 5 raw structs: 1 charge + 1 zero-capacity discharge dropped, 3 valid discharge cycles kept
    assert len(df) == 3
    assert list(df["cycle"]) == [1, 2, 3]
    stats = df.attrs["drop_stats"]
    assert stats["total_raw_cycles"] == 5
    assert stats["dropped_non_discharge"] == 1
    assert stats["dropped_missing_or_zero_capacity"] == 1
    assert stats["kept_discharge_cycles"] == 3
    # SOH normalized by first valid discharge capacity (1.85 Ah)
    assert df.attrs["soh_definition"] == "capacity / first_valid_discharge_capacity"
    assert abs(float(df["soh"].iloc[0]) - 1.0) < 1e-6
    assert abs(float(df["soh"].iloc[-1]) - (1.75 / 1.85)) < 1e-4


def test_parse_tiny_calce_xlsx_duplicates_overlaps_and_mapping(tmp_path):
    report_csv = tmp_path / "TEST_FIXTURE_calce_duplicate_report.csv"
    loader = CALCEDataLoader(
        raw_dir=FIXTURES_DIR / "TEST_FIXTURE_calce_tiny",
        duplicate_report_path=report_csv,
    )
    df = loader.load_cell("CS2_99")
    # 2 cycles from f1 + duplicate f1_DUP skipped + 2 cycles from f2 = 4 global cycles
    assert len(df) == 4
    assert list(df["cycle"]) == [1, 2, 3, 4]
    assert abs(float(df["soh"].iloc[0]) - 1.0) < 1e-6
    assert len(df.attrs["skipped_duplicate_files"]) == 1
    assert len(df.attrs["column_mappings"]) >= 2

    assert report_csv.exists()
    rep = pd.read_csv(report_csv)
    assert "EXACT_DUPLICATE_SHA256" in rep["event_type"].values
    assert "CYCLE_INDEX_OVERLAP_OR_RESET" in rep["event_type"].values


def test_calce_parser_fails_loudly_on_missing_column(tmp_path):
    bad_xlsx = FIXTURES_DIR / "TEST_FIXTURE_calce_tiny" / "TEST_FIXTURE_bad_missing_col.xlsx"
    with pytest.raises(ValueError, match="failed required column validation"):
        parse_calce_xlsx_files([bad_xlsx], cell_id="CS2_BAD", duplicate_report_path=tmp_path / "rep.csv")
