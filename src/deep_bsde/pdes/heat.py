"""Smoke-test PDE: d-dimensional heat equation (PLAN.md Step 2).

mu = 0, sigma = sqrt(2) * I, f = 0.
Exact solution at t = 0: u(0, xi) = E[g(xi + sqrt(2) * W_T)].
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
        raise NotImplementedError("TODO: Return initial state xi.")

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return zero drift.")

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return sqrt(2) * dw.")

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return zero generator.")

    def g(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Choose a test terminal condition g(x).")
