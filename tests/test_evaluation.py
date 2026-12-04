import pytest
import numpy as np
from src.evaluation.metrics import compute_regression_metrics, ppv_violation_rate, ppv_violation_details
from src.evaluation.physics_checks import PhysicalPlausibilityEngine
from src.uncertainty.calibration import evaluate_uncertainty_calibration
from src.uncertainty.conformal import SplitConformalPredictor


def test_metrics_computation():
    y_true = np.array([1.8, 1.7, 1.6, 1.5])
    y_pred = np.array([1.81, 1.69, 1.61, 1.49])
    m = compute_regression_metrics(y_true, y_pred)
    assert "rmse" in m and "mae" in m and "r2" in m
    assert m["rmse"] < 0.05
    assert m["r2"] > 0.90


def test_ppv_requires_explicit_eps():
    preds = {"B0005": ([1, 2, 3], [1.0, 0.95, 0.90])}
    with pytest.raises(TypeError):
        ppv_violation_rate(preds)  # eps is required with no silent default


def test_ppv_hand_computed_toy_cases():
    # Toy case: [1.0, 0.9, 0.95, 0.94] -> diffs [-0.10, +0.05, -0.01] (3 transitions)
    # eps=0.0  => 1/3 violates (+0.05 > 0.0)
    # eps=0.02 => 1/3 violates (+0.05 > 0.02)
    # eps=0.05 => 0/3 violates (+0.05 is NOT strictly > 0.05)
    preds = {"toy1": ([1, 2, 3, 4], [1.0, 0.9, 0.95, 0.94])}
    assert abs(ppv_violation_rate(preds, eps=0.0) - (1.0 / 3.0)) < 1e-9
    assert abs(ppv_violation_rate(preds, eps=0.02) - (1.0 / 3.0)) < 1e-9
    assert ppv_violation_rate(preds, eps=0.05) == 0.0

    # Multi-cell unweighted average across M=2 cells: (1/3 + 0.0) / 2 = 1/6
    multi = {
        "toy1": ([1, 2, 3, 4], [1.0, 0.9, 0.95, 0.94]),
        "toy2": ([1, 2, 3], [1.0, 0.98, 0.96]),
    }
    det = ppv_violation_details(multi, eps=0.0)
    assert abs(det["ppv_fraction"] - (1.0 / 6.0)) < 1e-9
    assert det["eps"] == 0.0
    assert "0-1 scale" in det["unit"]


def test_ppv_sorts_unsorted_cycles_and_rejects_bare_arrays():
    # Unsorted input: cycles=[1, 3, 2], soh=[1.0, 0.95, 0.90]
    # True cycle-ordered SOH is [1.0, 0.90, 0.95] -> transition 2->3 is +0.05 => PPV = 0.5
    # A buggy implementation that skips sorting sees [1.0, 0.95, 0.90] => PPV = 0.0 (would FAIL this assertion).
    unsorted_preds = {"shuffled_cell": ([1, 3, 2], [1.0, 0.95, 0.90])}
    assert ppv_violation_rate(unsorted_preds, eps=0.0) == 0.5

    # Bare list without cycle indices must raise TypeError
    with pytest.raises(TypeError):
        ppv_violation_rate({"bare": [1.0, 0.95, 0.90]}, eps=0.0)


def test_physics_plausibility_pass():
    preds = np.array([1.85, 1.80, 1.75, 1.70, 1.65])
    engine = PhysicalPlausibilityEngine()
    res = engine.evaluate_plausibility(preds, "B0005")
    assert res["status"] == "PASS"
    assert res["monotonicity_violations"] == 0


def test_physics_plausibility_fail_jump():
    preds = np.array([1.85, 1.80, 2.50, 1.70])
    engine = PhysicalPlausibilityEngine()
    res = engine.evaluate_plausibility(preds, "B0005")
    assert res["status"] in ["WARNING", "FAIL"]


def test_uncertainty_calibration():
    y_true = np.array([1.5, 1.6, 1.7])
    low = np.array([1.4, 1.5, 1.6])
    high = np.array([1.6, 1.7, 1.8])
    calib = evaluate_uncertainty_calibration(y_true, low, high, nominal_confidence=0.90)
    assert calib["picp_empirical_coverage"] == 100.0


def test_split_conformal_predictor():
    cp = SplitConformalPredictor(alpha=0.10)
    y_cal = np.array([1.80, 1.78, 1.75, 1.72, 1.70, 1.68, 1.65, 1.63, 1.60, 1.58])
    yhat_cal = y_cal - 0.02
    q_hat = cp.fit(y_cal, yhat_cal)
    assert abs(q_hat - 0.02) < 1e-6
    low, high = cp.predict_intervals(np.array([1.55, 1.50]))
    assert np.allclose(high - low, 0.04)
