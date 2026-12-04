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

from deep_bsde.pdes.base import SemilinearPDE


@dataclass
class HJBPDE(SemilinearPDE):
    """100-dimensional LQG Hamilton-Jacobi-Bellman PDE (Eq. 13)."""

    d: int = 100
    T: float = 1.0
    N: int = 20
    lam: float = 1.0

    def xi(self) -> torch.Tensor:
        raise NotImplementedError("TODO: Return zeros of shape (d,).")

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify mu from Eq. (1) and Eq. (13).")

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify sigma from Eq. (1) and Eq. (13).")

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Express -lam * ||grad u||^2 in terms of z = sigma^T grad u.")

    def g(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return ln((1 + ||x||^2) / 2).")
