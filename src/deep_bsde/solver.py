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

    def __init__(self, pde: SemilinearPDE, subnets: nn.ModuleList, init_u0 : float = 0.0) -> None:
        super().__init__()
        self.pde = pde
        self.subnets = subnets  # length N - 1, one per time step t_1 ... t_{N-1}
        assert len(subnets) == pde.N -1
        self.theta_u0 = nn.Parameter(torch.tensor(init_u0, dtype=torch.float32))
        self.theta_grad_u0 = nn.Parameter(torch.zeros(pde.d, dtype=torch.float32))

        # TODO: Initialize trainable parameters theta_u0 (scalar) and theta_grad_u0 (d-vector).
        # Note (PLAN.md): initialize theta_u0 near the expected scale when needed (e.g., Black-Scholes).

    def sample_paths(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Simulate paths X_{t_n} (Eq. 4) and Brownian increments dW_n (Eq. 6).

        Returns:
            x_paths: Tensor of shape (batch_size, N + 1, d)
            dw: Tensor of shape (batch_size, N, d)
        """
        with torch.no_grad():
            device = self.theta_u0.device
            dtype = self.theta_u0.dtype
            N = self.pde.N
            dt = self.pde.dt

            x_paths = torch.zeros(batch_size, self.pde.N+1, self.pde.d, device=device, dtype=dtype)
            x_paths[:,0,:] = self.pde.xi().to(device=device, dtype=dtype)

            dw = torch.randn(batch_size, self.pde.N, self.pde.d, device=device, dtype=dtype) * (dt ** 0.5)

            for n in range(N):
                t_n = n * dt
                x_n = x_paths[:, n, :]
                dw_n = dw[:, n, :]
                x_paths[:, n + 1, :] = (
                    x_n
                    + self.pde.mu(t_n, x_n) * dt
                    + self.pde.sigma_dw(t_n, x_n, dw_n)
                )

        return x_paths, dw


            

    def forward(self, x_paths: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        """March u(t_n, X_{t_n}) forward from t_0 to t_N = T using Eq. (5).

        Returns:
            u_terminal: Approximation u_hat of u(T, X_T), shape (batch_size,)
        """
        batch_size = x_paths.shape[0]
        N = self.pde.N
        dt = self.pde.dt

        u = self.theta_u0.expand(batch_size)

        for n in range(N):
            t_n = n * dt
            x_n = x_paths[:, n, :]
            dw_n = dw[:, n, :]

            if n == 0:
                grad_u0 = self.theta_grad_u0.unsqueeze(0).expand(batch_size, -1)
                z_n = self.pde.sigma_dw(t_n, x_n, grad_u0)
            else:
                z_n = self.subnets[n - 1](x_n)

            u = u - self.pde.f(t_n, x_n, u, z_n) * dt + torch.sum(z_n * dw_n, dim=1)

        return u


    def loss(self, x_paths: torch.Tensor, dw: torch.Tensor) -> torch.Tensor:
        """Compute terminal condition mismatch loss E[|g(X_T) - u_hat|^2] (Eq. 8)."""
        g = self.pde.g(x_paths[:,-1,:])
        u_hat = self.forward(x_paths,dw)
        l = torch.mean((g-u_hat)**2)
        return l


def train_solver(
    solver: DeepBSDESolver,
    config: SolverConfig,
    seed: int = 42,
    ref_value: float | None = None
) -> dict[str, list[float]]:
    """Train DeepBSDESolver with Adam and record iteration history.

    Returns:
        History dict (e.g., {"step": [...], "loss": [...], "u0": [...], "rel_error": [...]}).
    """

    torch.manual_seed(seed)
    solver.to(config.device)
    optimizer = torch.optim.Adam(solver.parameters(), lr=config.lr)

    history: dict[str, list[float]] = {
        "step": [],
        "loss": [],
        "u0": [],
        "rel_error": [],
    }

    for step in range(1, config.num_iterations + 1):
        solver.train()
        x_paths, dw = solver.sample_paths(config.batch_size)

        optimizer.zero_grad()
        loss = solver.loss(x_paths, dw)
        loss.backward()
        optimizer.step()

        if step == 1 or step % config.log_interval == 0 or step == config.num_iterations:
            solver.eval()
            with torch.no_grad():
                x_eval, dw_eval = solver.sample_paths(config.eval_batch_size)
                eval_loss = float(solver.loss(x_eval, dw_eval).item())
                u0_val = float(solver.theta_u0.item())
                rel_err = (
                    abs(u0_val - ref_value) / abs(ref_value)
                    if ref_value is not None and ref_value != 0.0
                    else float("nan")
                )

            history["step"].append(float(step))
            history["loss"].append(eval_loss)
            history["u0"].append(u0_val)
            history["rel_error"].append(rel_err)

    return history
    
