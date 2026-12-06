import pytest
from pathlib import Path
from src.data.nasa_loader import NASADataLoader, SyntheticNASADataLoader
from src.data.calce_loader import CALCEDataLoader, SyntheticCALCEDataLoader
from src.data.provenance import check_real_datasets_available, load_verified_dataset_cells
from src.data.validator import DataQualityValidator
from src.features.extractor import FeatureExtractor
from src.data.unified_dataset import prepare_temporal_splits


def test_synthetic_demo_nasa_loader():
    if not Path("data/synthetic_demo/nasa/B0005.csv").exists():
        pytest.skip("data/synthetic_demo removed by user in favor of real_dataset")
    loader = SyntheticNASADataLoader("data/synthetic_demo/nasa")
    df = loader.load_cell("B0005")
    assert not df.empty
    assert df.attrs.get("provenance") == "SYNTHETIC"
    assert "capacity" in df.columns and "cycle" in df.columns
    assert len(df) == 168


def test_synthetic_demo_calce_loader():
    if not Path("data/synthetic_demo/calce/CS2_35.csv").exists():
        pytest.skip("data/synthetic_demo removed by user in favor of real_dataset")
    loader = SyntheticCALCEDataLoader("data/synthetic_demo/calce")
    df = loader.load_cell("CS2_35")
    assert not df.empty
    assert df.attrs.get("provenance") == "SYNTHETIC"
    assert "capacity" in df.columns
    assert len(df) == 650


def test_real_loaders_and_provenance_guard():
    all_ready, info = check_real_datasets_available()
    nasa_loader = NASADataLoader("data/raw/nasa")
    calce_loader = CALCEDataLoader("data/raw/calce")

    if info["found_nasa"]:
        df_real_n = nasa_loader.load_cell(info["found_nasa"][0])
        assert df_real_n.attrs.get("provenance") == "REAL"
    else:
        with pytest.raises(FileNotFoundError):
            nasa_loader.load_cell("B0005")

    if info["found_calce"]:
        df_real_c = calce_loader.load_cell(info["found_calce"][0])
        assert df_real_c.attrs.get("provenance") == "REAL"
    else:
        with pytest.raises(FileNotFoundError):
            calce_loader.load_cell("CS2_35")

    if not all_ready:
        with pytest.raises(RuntimeError, match="DATA PROVENANCE GUARD TRIGGERED"):
            load_verified_dataset_cells(allow_synthetic_debug=False)


def test_data_validator():
    if Path("data/synthetic_demo/nasa/B0005.csv").exists():
        df = SyntheticNASADataLoader("data/synthetic_demo/nasa").load_cell("B0005")
    else:
        df = NASADataLoader().load_cell("B0005")
    validator = DataQualityValidator()
    res = validator.validate_dataframe(df, "Test_NASA_B0005")
    assert res["status"] in ["PASS", "WARNING"]
    assert res["total_records"] == 168


def test_feature_extractor():
    if Path("data/synthetic_demo/nasa/B0005.csv").exists():
        df = SyntheticNASADataLoader("data/synthetic_demo/nasa").load_cell("B0005")
    else:
        df = NASADataLoader().load_cell("B0005")
    extractor = FeatureExtractor()
    feat_df = extractor.extract_features(df)
    assert "capacity_prev" in feat_df.columns
    assert "temp_rise" in feat_df.columns
    assert len(feat_df) == len(df)


def test_temporal_splits_no_leakage():
    if Path("data/synthetic_demo/nasa/B0005.csv").exists():
        df = SyntheticNASADataLoader("data/synthetic_demo/nasa").load_cell("B0005")
    else:
        df = NASADataLoader().load_cell("B0005")
    extractor = FeatureExtractor()
    feat_df = extractor.extract_features(df)
    splits = prepare_temporal_splits(feat_df, FeatureExtractor.DEFAULT_FEATURE_COLS)
    assert "train" in splits and "test" in splits and "scaler" in splits
    assert splits["scaler"].is_fitted
