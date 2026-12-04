"""Reaction-diffusion PDE for hidden-layer ablation (Paper pp. 11-12, Eq. 19-20, Table 1).

Parameters from paper (pp. 11-12) & PLAN.md Step 6:
    d = 100, T = 1.0, N = 30, kappa = 1.6, lam = 0.1
    Exact oscillating solution u*(t, x) in Eq. (20).
    Training: 40,000 iterations (lr = 0.01 for first half, 0.001 for second half),
              ResidualSubNetwork with H in {0, 1, 2, 3, 4}.
"""

from dataclasses import dataclass

import torch

from deep_bsde.pdes.base import SemilinearPDE


@dataclass
class ReactionDiffusionPDE(SemilinearPDE):
    """100-dimensional reaction-diffusion PDE (Eq. 19-20) used in Table 1."""

    d: int = 100
    T: float = 1.0
    N: int = 30
    kappa: float = 1.6
    lam: float = 0.1

    def exact_solution(self, t: float, x: torch.Tensor) -> torch.Tensor:
        """Explicit oscillating solution u*(t, x) from Eq. (20)."""
        raise NotImplementedError("TODO: Implement Eq. (20) exact solution u*(t, x).")

    def xi(self) -> torch.Tensor:
        raise NotImplementedError("TODO: Choose initial point xi (PLAN.md notes likely zeros).")

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify mu from Eq. (19).")

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify sigma from Eq. (19).")

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Implement min(1, (y - u*(t, x))^2) from Eq. (19).")

    def g(self, x: torch.Tensor) -> torch.Tensor:
        return self.exact_solution(self.T, x)
