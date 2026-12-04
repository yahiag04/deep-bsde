"""Allen-Cahn Equation with double-well potential (Paper p. 8, Eq. 15, Fig. 3).

Parameters from paper (p. 8) & PLAN.md Step 4:
    d = 100, T = 0.3 (also sweep T in (0, 0.3] for Fig. 3 bottom), N = 20, xi = (0, ..., 0)
    Initial condition before time-flip: u(0, x) = g(x) = 1 / (2 + 0.4 * ||x||^2)
    Apply time transformation t -> T - t to put Eq. (15) into form Eq. (1).
    Target u(0.3, 0) ~ 0.0528, relative error ~ 0.30%
    Training: lr = 5e-4, 4000 iterations, batch_size = 64
"""

from dataclasses import dataclass

import torch

from deep_bsde.pdes.base import SemilinearPDE


@dataclass
class AllenCahnPDE(SemilinearPDE):
    """100-dimensional Allen-Cahn PDE (Eq. 15) after time-reversal t -> T - t."""

    d: int = 100
    T: float = 0.3
    N: int = 20

    def xi(self) -> torch.Tensor:
        raise NotImplementedError("TODO: Return zeros of shape (d,).")

    def mu(self, t: float, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify mu after t -> T - t.")

    def sigma_dw(self, t: float, x: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify sigma after t -> T - t.")

    def f(self, t: float, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Identify f after t -> T - t.")

    def g(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("TODO: Return 1 / (2 + 0.4 * ||x||^2).")
