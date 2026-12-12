"""Smoke-test PDE: d-dimensional heat equation (PLAN.md Step 2).

mu = 0, sigma = sqrt(2) * I, f = 0.
With g(x) = mean(x_i^2), exact solution at t = 0, xi = 0 is:
    u(0, 0) = E[mean((sqrt(2) * W_T)^2)] = 2 * T.
"""

from dataclasses import dataclass

import torch

from deep_bsde.pdes.base import SemilinearPDE


@dataclass
class HeatPDE(SemilinearPDE):
    """Linear heat equation for testing the Deep BSDE solver before nonlinear PDEs."""

    d: int = 100
    T: float = 1.0
    N: int = 20

    def xi(self) -> torch.Tensor:
        return torch.zeros(self.d, dtype=torch.float32)

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        return (2.0 ** 0.5) * dw

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(y)

    def g(self, x: torch.Tensor) -> torch.Tensor:
        return torch.mean(x ** 2, dim=1)
