from typing import Dict, Optional, Tuple
import torch
import torch.nn as nn
from src.physics.equations import PHYSICS_REGISTRY

VALID_MONO_MODES = ("consecutive_pred", "prev_true")


class PhysicsResidualModule(nn.Module):
    """PyTorch Differentiable Residual & Monotonicity Constraint Module.

    Legacy behavior is preserved verbatim when unscale_cycles=False, sort_cycles=False,
    consecutive_only=False, mono_mode="consecutive_pred", mono_eps=0.0, q0_scale=1.0.

    Fixed mode supports:
    - Unscaling cycle_tensor back to raw cycle indices before evaluating Q_phys(t).
    - Sorting batch samples by raw cycle index and evaluating monotonicity strictly on
      consecutive cycle transitions (dt == 1).
    - Two Eq. 5 monotonicity formulations on 0-1 SOH (capacity / q0):
        * "consecutive_pred": ReLU(SOH_hat(k+1) - SOH_hat(k) - eps)^2
        * "prev_true":        ReLU(SOH_hat(k+1) - SOH_true(k) - eps)^2
    """

    def __init__(
        self,
        equation_name: str,
        params: Dict[str, float],
        gamma_monotonicity: float = 0.5,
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
        if mono_mode not in VALID_MONO_MODES:
            raise ValueError(f"Unknown mono_mode '{mono_mode}'. Must be one of {VALID_MONO_MODES}.")
        self.equation_name = equation_name
        self.params = params
        self.gamma = gamma_monotonicity
        self.model = PHYSICS_REGISTRY[equation_name]
        self.unscale_cycles = unscale_cycles
        self.cycle_mean = float(cycle_mean)
        self.cycle_std = float(cycle_std) if float(cycle_std) > 1e-8 else 1.0
        self.sort_cycles = sort_cycles
        self.consecutive_only = consecutive_only
        self.mono_mode = mono_mode
        self.mono_eps = float(mono_eps)
        self.normalize_soh = bool(normalize_soh)

    def _resolve_cycles(self, cycle_tensor: torch.Tensor) -> torch.Tensor:
        if self.unscale_cycles:
            return cycle_tensor * self.cycle_std + self.cycle_mean
        return cycle_tensor

    def compute_terms(
        self,
        cycle_tensor: torch.Tensor,
        predicted_capacity: torch.Tensor,
        y_true: Optional[torch.Tensor] = None,
        q0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute (loss_residual, loss_monotonicity) independently without outer weights."""
        t_eval = self._resolve_cycles(cycle_tensor)
        q_phys = self.model(
            t_eval,
            self.params["q0"],
            self.params["alpha"],
            self.params["beta"],
        )
        loss_residual = torch.mean((predicted_capacity - q_phys) ** 2)

        # Resolve SOH scale (0-1) if normalize_soh is active
        q_flat = predicted_capacity.reshape(-1)
        if self.normalize_soh:
            if q0 is not None:
                q0_flat = torch.clamp(q0.reshape(-1).to(predicted_capacity.device), min=1e-6)
            else:
                q0_val = max(1e-6, float(self.params.get("q0", 1.0)))
                q0_flat = torch.full_like(q_flat, q0_val)
            soh_pred = q_flat / q0_flat
            soh_true = (y_true.reshape(-1) / q0_flat) if y_true is not None else None
        else:
            soh_pred = q_flat
            soh_true = y_true.reshape(-1) if y_true is not None else None

        if soh_pred.shape[0] <= 1:
            return loss_residual, torch.tensor(0.0, device=predicted_capacity.device)

        if self.sort_cycles:
            t_flat = t_eval.reshape(-1)
            order = torch.argsort(t_flat)
            t_sorted = t_flat[order]
            soh_pred_sorted = soh_pred[order]
            soh_true_sorted = soh_true[order] if soh_true is not None else None

            if self.mono_mode == "prev_true":
                if soh_true_sorted is None:
                    raise ValueError("y_true must be provided when mono_mode='prev_true'.")
                raw_diff = soh_pred_sorted[1:] - soh_true_sorted[:-1]
            else:
                raw_diff = soh_pred_sorted[1:] - soh_pred_sorted[:-1]

            if self.consecutive_only:
                dt = t_sorted[1:] - t_sorted[:-1]
                mask = torch.abs(dt - 1.0) < 1e-2
                if torch.any(mask):
                    violation = torch.relu(raw_diff[mask] - self.mono_eps)
                    loss_monotonicity = torch.mean(violation ** 2)
                else:
                    loss_monotonicity = torch.tensor(0.0, device=predicted_capacity.device)
            else:
                violation = torch.relu(raw_diff - self.mono_eps)
                loss_monotonicity = torch.mean(violation ** 2)
        else:
            if self.mono_mode == "prev_true":
                if soh_true is None:
                    raise ValueError("y_true must be provided when mono_mode='prev_true'.")
                raw_diff = soh_pred[1:] - soh_true[:-1]
            else:
                raw_diff = soh_pred[1:] - soh_pred[:-1]
            violation = torch.relu(raw_diff - self.mono_eps)
            loss_monotonicity = torch.mean(violation ** 2)

        return loss_residual, loss_monotonicity

    def forward(
        self,
        cycle_tensor: torch.Tensor,
        predicted_capacity: torch.Tensor,
        y_true: Optional[torch.Tensor] = None,
        q0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute weighted physics loss (legacy formula) plus individual residual & monotonicity terms."""
        loss_residual, loss_monotonicity = self.compute_terms(
            cycle_tensor, predicted_capacity, y_true=y_true, q0=q0
        )
        total_physics_loss = loss_residual + self.gamma * loss_monotonicity
        return total_physics_loss, loss_residual, loss_monotonicity
