"""Step 1: Monte Carlo baselines (no neural network).

Targets from paper & PLAN.md:
    - HJB Eq. (14) with d = 100, T = 1:
        * u(0, 0) ~ 4.59 at lambda = 1
        * Curve for lambda in [1, 50] (Fig. 2 bottom)
    - Linear Black-Scholes without default risk (delta = 1 or Q = 0, p. 6):
        * u_tilde(0, (100, ..., 100)) ~ 60.781
"""

import numpy as np


def mc_hjb(lam: float = 1.0, d: int = 100, T: float = 1.0, num_paths: int = 100_000) -> float:
    """Compute exact HJB solution at (0, 0) via Monte Carlo on Eq. (14)."""
    #raise NotImplementedError("TODO: Implement Eq. (14) Monte Carlo baseline.")

    rng = np.random.default_rng(42)

    G = rng.normal(size=(num_paths,d))
    W_t = G*np.sqrt(T)
    X_T = np.sqrt(2) * W_t

    row_sum_sq = np.einsum('ij,ij->i', X_T, X_T)

    result = np.log((1+row_sum_sq) / 2)

    return float((-1/lam) * np.log(np.mean(np.exp(-lam*result))))



def mc_black_scholes_linear(
    d: int = 100,
    T: float = 1.0,
    rate: float = 0.02,
    mu_bar: float = 0.02,
    sigma_bar: float = 0.2,
    x0_val: float = 100.0,
    num_paths: int = 100_000,
    discount: bool = False,
) -> float:
    """Compute linear Black-Scholes price (no default risk) via exact GBM Monte Carlo.

    Uses the closed-form geometric Brownian motion solution at terminal time T:
        X_T = x0 * exp((mu_bar - 0.5 * sigma_bar^2) * T + sigma_bar * sqrt(T) * G)

    Note: The paper's linear comparison (~60.781, p. 6) omits the -R*u term
    (discount=False). Setting discount=True applies exp(-rate * T) (~59.575).
    """
    rng = np.random.default_rng(42)
    G = rng.normal(size=(num_paths, d))
    X_T = x0_val * np.exp((mu_bar - 0.5 * sigma_bar**2) * T + sigma_bar * np.sqrt(T) * G)
    avg = float(np.mean(X_T.min(axis=1)))
    if discount:
        return float(avg * np.exp(-rate * T))
    return avg



if __name__ == "__main__":
    print("Run Monte Carlo baselines after implementing mc_hjb and mc_black_scholes_linear.")
    print(mc_black_scholes_linear())
    print(mc_hjb())
