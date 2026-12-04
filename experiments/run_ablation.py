"""Step 6: Hidden-layer ablation (Paper pp. 11-12, Eq. 19-20, Table 1).

Configuration:
    - ReactionDiffusionPDE: d = 100, kappa = 1.6, lam = 0.1, T = 1.0, N = 30
    - ResidualSubNetwork with H in {0, 1, 2, 3, 4} hidden layers of width d
    - 40,000 iterations: lr = 0.01 for first 20k, lr = 0.001 for second 20k
    - 5 seeds per configuration
    - Paper relative errors: 2.29%, 0.90%, 0.60%, 0.56%, 0.53%
"""


def run_ablation(hidden_layers: tuple[int, ...] = (0, 1, 2, 3, 4), num_seeds: int = 5) -> None:
    """Reproduce Table 1 across hidden-layer counts H = 0..4."""
    raise NotImplementedError("TODO: Implement Table 1 ablation runner.")


if __name__ == "__main__":
    run_ablation()
