"""Base interface for semilinear parabolic PDEs of the form Eq. (1)."""

from abc import ABC, abstractmethod
from dataclasses import dataclass

import torch


@dataclass
class SemilinearPDE(ABC):
    """Semilinear parabolic PDE defined by (mu, sigma, f, g, T, N, d, xi).

    Eq. (1):
        du/dt + 1/2 Tr(sigma sigma^T Hess_x u) + grad_u . mu + f(t, x, u, sigma^T grad_u) = 0
        u(T, x) = g(x)
    """

    d: int
    T: float
    N: int

    @property
    def dt(self) -> float:
        return self.T / self.N

    @abstractmethod
    def xi(self) -> torch.Tensor:
        """Initial state X_0 = xi of shape (d,)."""

    @abstractmethod
    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        """Drift coefficient mu(t, x), shape (batch_size, d)."""

    @abstractmethod
    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        """Diffusion increment sigma(t, x) @ dW_n, shape (batch_size, d)."""

    @abstractmethod
    def f(
        self,
        t: float,
        x: torch.Tensor,
        y: torch.Tensor,
        z: torch.Tensor,
    ) -> torch.Tensor:
        """Nonlinear generator f(t, x, u, sigma^T grad_u), shape (batch_size,)."""

    @abstractmethod
    def g(self, x: torch.Tensor) -> torch.Tensor:
        """Terminal condition u(T, x) = g(x), shape (batch_size,)."""
