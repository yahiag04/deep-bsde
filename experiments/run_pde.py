"""Steps 2-5: Train a PDE across 5 seeds, report mean +/- std, and save plots.

Examples:
    python experiments/run_pde.py --pde heat
    python experiments/run_pde.py --pde hjb --seeds 5
    python experiments/run_pde.py --pde allen_cahn --seeds 5
    python experiments/run_pde.py --pde black_scholes --seeds 5
"""

import argparse
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_pde(name: str):
    """Instantiate one of: heat, hjb, allen_cahn, black_scholes."""
    raise NotImplementedError("TODO: Map CLI name to PDE + SolverConfig.")


def run_multi_seed(pde_name: str, num_seeds: int = 5) -> None:
    """Run DeepBSDESolver for `num_seeds` seeds and save metrics & convergence plots."""
    raise NotImplementedError("TODO: Loop over seeds, call train_solver, aggregate & plot.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Deep BSDE experiments.")
    parser.add_argument(
        "--pde",
        choices=["heat", "hjb", "allen_cahn", "black_scholes"],
        required=True,
        help="Which PDE benchmark to run.",
    )
    parser.add_argument("--seeds", type=int, default=5, help="Number of random seeds.")
    args = parser.parse_args()
    run_multi_seed(args.pde, args.seeds)


if __name__ == "__main__":
    main()
