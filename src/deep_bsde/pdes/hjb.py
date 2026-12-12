"""Hamilton-Jacobi-Bellman (HJB) Equation (Paper pp. 6-7, Eq. 12-14, Fig. 2).

Parameters from paper (p. 7) & PLAN.md Step 3:
    d = 100, T = 1.0, N = 20, xi = (0, ..., 0), lam = 1.0 (sweep lam in [1, 50] for Fig. 2 bottom)
    g(x) = ln((1 + ||x||^2) / 2)
    Exact solution Eq. (14): u(t, x) = -(1/lam) * ln E[exp(-lam * g(x + sqrt(2) * W_{T-t}))]
    Target u(0, 0) ~ 4.59 at lam = 1, relative error ~ 0.17%
    Training: lr = 0.01, 2000 iterations, batch_size = 64
"""

from dataclasses import dataclass

import torch
import math

from deep_bsde.pdes.base import SemilinearPDE


@dataclass
class HJBPDE(SemilinearPDE):
    """100-dimensional LQG Hamilton-Jacobi-Bellman PDE (Eq. 13)."""

    d: int = 100
    T: float = 1.0
    N: int = 20
    lam: float = 1.0

    def xi(self) -> torch.Tensor:
        return torch.zeros(self.d)
    

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(x)

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        return math.sqrt(2)*dw

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return (-self.lam / 2) * torch.sum(z**2, dim=1)

    def g(self, x: torch.Tensor) -> torch.Tensor:
        return torch.log((1+torch.sum(x**2, dim=1)) / 2)
