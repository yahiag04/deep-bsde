"""Shared Deep BSDE solver (Eq. 4-8, Fig. 4, p. 11)."""

from dataclasses import dataclass

import torch
from torch import nn

from deep_bsde.pdes.base import SemilinearPDE


@dataclass
class SolverConfig:
    """Training hyperparameters for the Deep BSDE solver."""

    batch_size: int = 64
    num_iterations: int = 2000
    lr: float = 0.01
    eval_batch_size: int = 1024
    log_interval: int = 100
    device: str = "cpu"


class DeepBSDESolver(nn.Module):
    """Deep BSDE solver stacking N - 1 sub-networks across time steps t_1 ... t_{N-1}.

    Parameters optimized simultaneously (Eq. 8):
        theta = {theta_u0, theta_grad_u0, theta_1, ..., theta_{N-1}}
    """

    def __init__(self, pde: SemilinearPDE, subnets: nn.ModuleList) -> None:
        super().__init__()
        self.pde = pde
        self.subnets = subnets  # length N - 1, one per time step t_1 ... t_{N-1}

        # TODO: Initialize trainable parameters theta_u0 (scalar) and theta_grad_u0 (d-vector).
        # Note (PLAN.md): initialize theta_u0 near the expected scale when needed (e.g., Black-Scholes).
        raise NotImplementedError("TODO: Initialize theta_u0, theta_grad_u0, and validate subnets.")

    def sample_paths(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate paths X_{t_n} (Eq. 4) and Brownian increments dW_n (Eq. 6).

        Returns:
            x_paths: Tensor of shape (batch_size, N + 1, d)
            dw: Tensor of shape (batch_size, N, d)
        """
        raise NotImplementedError("TODO: Implement Euler-Maruyama path simulation (Eq. 4).")

    def forward(self, x_paths: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        """March u(t_n, X_{t_n}) forward from t_0 to t_N = T using Eq. (5).

        Returns:
            u_terminal: Approximation u_hat of u(T, X_T), shape (batch_size,)
        """
        raise NotImplementedError("TODO: Implement BSDE forward march (Eq. 5, Fig. 4).")

    def loss(self, x_paths: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        """Compute terminal condition mismatch loss E[|g(X_T) - u_hat|^2] (Eq. 8)."""
        raise NotImplementedError("TODO: Implement Eq. (8) MSE loss.")


def train_solver(
    solver: DeepBSDESolver,
    config: SolverConfig,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Train DeepBSDESolver with Adam and record iteration history.

    Returns:
        History dict (e.g., {"step": [...], "loss": [...], "u0": [...], "rel_error": [...]}).
    """
    raise NotImplementedError("TODO: Implement Adam training loop (p. 11).")
