from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from src.physics.residual import PhysicsResidualModule


class PINNCompositeLoss(nn.Module):
    """Composite Loss Function for Physics-Informed Neural Network.

    Legacy mode (decoupled=False, default):
        L_total = L_data + lambda_physics * (L_residual + gamma_monotonicity * L_monotonicity)
        Note: if lambda_physics <= 0, both residual and monotonicity terms are skipped.

    Fixed decoupled mode (decoupled=True):
        L_total = L_data + alpha_physics * L_residual + beta_monotonicity * L_monotonicity
        Allows alpha_physics == 0 while beta_monotonicity > 0 (and vice versa),
        supporting mono_mode in {"consecutive_pred", "prev_true"} with explicit mono_eps.
    """

    def __init__(
        self,
        equation_name: str,
        physics_params: Dict[str, float],
        lambda_physics: float = 0.05,
        gamma_monotonicity: float = 0.5,
        decoupled: bool = False,
        alpha_physics: Optional[float] = None,
        beta_monotonicity: Optional[float] = None,
        unscale_cycles: bool = False,
        cycle_mean: float = 0.0,
        cycle_std: float = 1.0,
        sort_cycles: bool = False,
        consecutive_only: bool = False,
        mono_mode: str = "consecutive_pred",
        mono_eps: float = 0.0,
        normalize_soh: bool = False,
    ):
        super().__init__()
        self.lambda_physics = lambda_physics
        self.decoupled = decoupled
        self.alpha_physics = float(lambda_physics if alpha_physics is None else alpha_physics)
        self.beta_monotonicity = float(
            lambda_physics * gamma_monotonicity if beta_monotonicity is None else beta_monotonicity
        )
        self.mono_mode = mono_mode
        self.mono_eps = float(mono_eps)
        self.mse_loss = nn.MSELoss()
        self.physics_residual = PhysicsResidualModule(
            equation_name=equation_name,
            params=physics_params,
            gamma_monotonicity=gamma_monotonicity,
            unscale_cycles=unscale_cycles,
            cycle_mean=cycle_mean,
            cycle_std=cycle_std,
            sort_cycles=sort_cycles,
            consecutive_only=consecutive_only,
            mono_mode=mono_mode,
            mono_eps=mono_eps,
            normalize_soh=normalize_soh,
        )

    def forward(
        self,
        y_pred: torch.Tensor,
        y_true: torch.Tensor,
        cycles: torch.Tensor,
        q0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute composite PINN loss and return (loss_total, loss_data, loss_phys_or_res, loss_mono)."""
        loss_data = self.mse_loss(y_pred, y_true)

        if self.decoupled:
            loss_res, loss_mono = self.physics_residual.compute_terms(
                cycles, y_pred, y_true=y_true, q0=q0
            )
            loss_total = loss_data + self.alpha_physics * loss_res + self.beta_monotonicity * loss_mono
            return loss_total, loss_data, loss_res, loss_mono

        # Original coupled legacy path preserved verbatim
        if self.lambda_physics > 0:
            loss_phys, loss_res, loss_mono = self.physics_residual(
                cycles, y_pred, y_true=y_true, q0=q0
            )
            loss_total = loss_data + self.lambda_physics * loss_phys
        else:
            loss_phys = torch.tensor(0.0, device=y_pred.device)
            loss_mono = torch.tensor(0.0, device=y_pred.device)
            loss_total = loss_data

        return loss_total, loss_data, loss_phys, loss_mono
