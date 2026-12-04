import pytest
import torch
import numpy as np
from src.physics.equations import PowerLawModel, ExponentialModel, ModifiedLogisticModel
from src.physics.fitting import fit_physics_equation, select_best_physics_equation
from src.physics.residual import PhysicsResidualModule
from src.physics.loss import PINNCompositeLoss


def test_physics_equations_numpy():
    t = np.array([1.0, 50.0, 100.0])
    power = PowerLawModel()
    q_pow = power(t, q0=2.0, alpha=0.01, beta=0.8)
    assert len(q_pow) == 3
    assert q_pow[0] > q_pow[-1]


def test_physics_equations_torch_grad():
    t = torch.tensor([1.0, 20.0, 50.0], requires_grad=False)
    pred_q = torch.tensor([1.8, 1.6, 1.4], requires_grad=True)
    residual_mod = PhysicsResidualModule("power_law", {"q0": 1.85, "alpha": 0.01, "beta": 0.8})
    loss_tot, loss_res, loss_mono = residual_mod(t, pred_q)
    loss_tot.backward()
    assert pred_q.grad is not None
    assert torch.all(torch.isfinite(pred_q.grad))


def test_physics_fitting():
    t = np.arange(1, 60)
    q = 1.85 - 0.005 * (t ** 0.8)
    params, metrics = fit_physics_equation("power_law", t, q, q0_initial=1.85)
    assert "alpha" in params and "beta" in params
    assert metrics["r2"] > 0.95


def test_decoupled_loss_and_monotonicity_variants():
    legacy = PINNCompositeLoss(
        "power_law", {"q0": 1.85, "alpha": 0.01, "beta": 0.8},
        lambda_physics=0.0, gamma_monotonicity=0.5, decoupled=False,
    )
    t_raw = torch.tensor([[10.0], [11.0], [12.0]])
    y_pred = torch.tensor([[1.60], [1.75], [1.70]])
    y_true = torch.tensor([[1.60], [1.59], [1.58]])
    tot_leg, data_leg, _, mono_leg = legacy(y_pred, y_true, t_raw)
    assert float(mono_leg) == 0.0
    assert torch.isclose(tot_leg, data_leg)

    dec_pred = PINNCompositeLoss(
        "power_law", {"q0": 2.0, "alpha": 0.01, "beta": 0.8},
        decoupled=True, alpha_physics=0.0, beta_monotonicity=0.05,
        unscale_cycles=True, cycle_mean=11.0, cycle_std=1.0,
        sort_cycles=True, consecutive_only=True,
        mono_mode="consecutive_pred", mono_eps=0.01, normalize_soh=True,
    )
    t_shuf_scaled = torch.tensor([[1.0], [-1.0], [0.0]])
    q_shuf = torch.tensor([[1.70], [1.60], [1.75]])
    y_true_shuf = torch.tensor([[1.58], [1.60], [1.59]])
    q0_tensor = torch.tensor([[2.0], [2.0], [2.0]])
    tot_a, data_a, _, mono_a = dec_pred(q_shuf, y_true_shuf, t_shuf_scaled, q0=q0_tensor)
    expected_mono_a = 0.5 * ((0.875 - 0.80 - 0.01) ** 2 + 0.0)
    assert abs(float(mono_a) - expected_mono_a) < 1e-6
    assert float(tot_a) > float(data_a)

    dec_true = PINNCompositeLoss(
        "power_law", {"q0": 2.0, "alpha": 0.01, "beta": 0.8},
        decoupled=True, alpha_physics=0.0, beta_monotonicity=0.05,
        unscale_cycles=True, cycle_mean=11.0, cycle_std=1.0,
        sort_cycles=True, consecutive_only=True,
        mono_mode="prev_true", mono_eps=0.01, normalize_soh=True,
    )
    _, _, _, mono_b = dec_true(q_shuf, y_true_shuf, t_shuf_scaled, q0=q0_tensor)
    expected_mono_b = 0.5 * (((0.875 - 0.80 - 0.01) ** 2) + ((0.85 - 0.795 - 0.01) ** 2))
    assert abs(float(mono_b) - expected_mono_b) < 1e-6
