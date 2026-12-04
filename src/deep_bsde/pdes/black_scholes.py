"""Nonlinear Black-Scholes Equation with Default Risk (Paper pp. 5-6, Eq. 9-11, Fig. 1).

Parameters from paper (p. 5) & PLAN.md Step 5:
    d = 100, T = 1.0, N = 40, xi = (100, ..., 100)
    delta = 2/3, R = 0.02, mu_bar = 0.02, sigma_bar = 0.2
    v_h = 50, v_l = 70, gamma_h = 0.2, gamma_l = 0.02
    g(x) = min{x_1, ..., x_100}
    Target u(0, xi) ~ 57.300 (linear no-default baseline u_tilde ~ 60.781)
    Training: lr = 0.008, 6000 iterations, batch_size = 64
"""

from dataclasses import dataclass

import torch

from deep_bsde.pdes.base import SemilinearPDE


def default_intensity(
    y: torch.Tensor,
    v_h: float = 50.0,
    v_l: float = 70.0,
    gamma_h: float = 0.20,
    gamma_l: float = 0.02,
) -> torch.Tensor:
    """Piecewise-linear default intensity Q(y) from Eq. (10).

    Moved from `examples/sde.py` and adapted to `torch.where` for autograd.
    """
    slope = (gamma_h - gamma_l) / (v_h - v_l)
    q = gamma_h + slope * (y - v_h)
    q = torch.where(y <= v_h, gamma_h, q)
    q = torch.where(y >= v_l, gamma_l, q)
    return q


@dataclass
class BlackScholesDefaultRiskPDE(SemilinearPDE):
    """100-dimensional nonlinear Black-Scholes PDE with default risk (Eq. 11)."""

    d: int = 100
    T: float = 1.0
    N: int = 40
    delta: float = 2.0 / 3.0
    rate: float = 0.02
    mu_bar: float = 0.02
    sigma_bar: float = 0.2
    v_h: float = 50.0
    v_l: float = 70.0
    gamma_h: float = 0.20
    gamma_l: float = 0.02
    x0_val: float = 100.0

    def xi(self) -> torch.Tensor:
        raise NotImplementedError("TODO: Return (100, ..., 100) tensor of shape (d,).")

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return geometric Brownian drift mu_bar * x.")

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return sigma_bar * x * dw (Eq. 11).")

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        # Preserved from your implementation in examples/sde.py (Eq. 9).
        q = default_intensity(y, self.v_h, self.v_l, self.gamma_h, self.gamma_l)
        return -(1.0 - self.delta) * q * y - self.rate * y

    def g(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return min_i x_i across coordinate dim.")
