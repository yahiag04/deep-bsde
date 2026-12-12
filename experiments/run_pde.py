"""Steps 2-5: Train a PDE across 5 seeds, report mean +/- std, and save plots.

Examples:
    python experiments/run_pde.py --pde heat --seeds 1
    python experiments/run_pde.py --pde hjb --seeds 5
    python experiments/run_pde.py --pde allen_cahn --seeds 5
    python experiments/run_pde.py --pde black_scholes --seeds 5
"""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from torch import nn

from deep_bsde import DeepBSDESolver, SolverConfig, SubNetwork
from deep_bsde.pdes import HJBPDE, HeatPDE, SemilinearPDE
from deep_bsde.solver import train_solver

try:
    from experiments.mc_baselines import mc_hjb
except ImportError:
    from mc_baselines import mc_hjb

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"


def build_pde(name: str) -> tuple[SemilinearPDE, SolverConfig, float | None, float]:
    """Instantiate one of: heat, hjb, allen_cahn, black_scholes.

    Returns:
        (pde, config, ref_value, init_u0)
    """
    if name == "heat":
        pde = HeatPDE()
        config = SolverConfig(batch_size=64, num_iterations=1500, lr=0.01, log_interval=100)
        ref_value = 2.0 * pde.T
        init_u0 = 0.0
        return pde, config, ref_value, init_u0

    if name == "hjb":
        pde = HJBPDE(d=100, T=1.0, N=20, lam=1.0)
        config = SolverConfig(batch_size=64, num_iterations=2000, lr=0.01, log_interval=100)
        ref_value = mc_hjb(lam=pde.lam, d=pde.d, T=pde.T, num_paths=200_000)
        init_u0 = 0.0
        return pde, config, ref_value, init_u0

    raise NotImplementedError(f"TODO: Add '{name}' configuration after implementing its PDE.")


def save_convergence_plot(
    pde_name: str,
    histories: list[dict[str, list[float]]],
    ref_value: float | None,
) -> Path:
    """Save mean +/- std convergence plot of theta_u0 (or relative error) to results/."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    steps = np.array(histories[0]["step"])
    u0_runs = np.array([h["u0"] for h in histories])
    u0_mean = u0_runs.mean(axis=0)
    u0_std = u0_runs.std(axis=0)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    axes[0].plot(steps, u0_mean, label="Mean $\\theta_{u_0}$")
    axes[0].fill_between(steps, u0_mean - u0_std, u0_mean + u0_std, alpha=0.25)
    if ref_value is not None:
        axes[0].axhline(ref_value, color="r", linestyle="--", label=f"Ref ({ref_value:.4f})")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("$\\theta_{u_0}$")
    axes[0].set_title(f"{pde_name}: learned $u(0, \\xi)$")
    axes[0].legend()

    losses = np.array([h["loss"] for h in histories])
    axes[1].semilogy(steps, losses.mean(axis=0))
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("Eval MSE loss")
    axes[1].set_title(f"{pde_name}: terminal loss")

    fig.tight_layout()
    out_path = RESULTS_DIR / f"{pde_name}_convergence.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def save_metrics(
    pde_name: str,
    config: SolverConfig,
    histories: list[dict[str, list[float]]],
    ref_value: float | None,
) -> Path:
    """Save per-seed training curves and aggregate summary to results/<pde>_metrics.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    final_u0 = np.array([h["u0"][-1] for h in histories])
    final_rel = np.array([h["rel_error"][-1] for h in histories])

    payload = {
        "pde": pde_name,
        "num_seeds": len(histories),
        "config": asdict(config),
        "ref_value": ref_value,
        "summary": {
            "u0_mean": float(final_u0.mean()),
            "u0_std": float(final_u0.std()),
            "rel_error_mean": float(final_rel.mean()),
            "rel_error_std": float(final_rel.std()),
        },
        "histories": histories,
    }
    out_path = RESULTS_DIR / f"{pde_name}_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return out_path


def run_multi_seed(pde_name: str, num_seeds: int = 5) -> None:
    """Run DeepBSDESolver for `num_seeds` seeds and save metrics & convergence plots."""
    pde, config, ref_value, init_u0 = build_pde(pde_name)
    histories: list[dict[str, list[float]]] = []

    for seed in range(num_seeds):
        subnets = nn.ModuleList(
            [SubNetwork(pde.d, pde.d + 10, pde.d) for _ in range(pde.N - 1)]
        )
        solver = DeepBSDESolver(pde, subnets, init_u0=init_u0)
        history = train_solver(solver, config, seed=seed, ref_value=ref_value)
        histories.append(history)

        print(
            f"[seed={seed}] u0={history['u0'][-1]:.5f} | "
            f"loss={history['loss'][-1]:.5e} | "
            f"rel_err={history['rel_error'][-1] * 100:.3f}%"
        )

    final_u0 = np.array([h["u0"][-1] for h in histories])
    final_rel = np.array([h["rel_error"][-1] for h in histories])
    print(
        f"\nSummary ({pde_name}, {num_seeds} seeds): "
        f"u0 = {final_u0.mean():.5f} +/- {final_u0.std():.5f} | "
        f"rel_err = {final_rel.mean() * 100:.3f}% +/- {final_rel.std() * 100:.3f}%"
    )

    metrics_path = save_metrics(pde_name, config, histories, ref_value)
    print(f"Saved metrics to {metrics_path}")
    out_path = save_convergence_plot(pde_name, histories, ref_value)
    print(f"Saved plot to {out_path}")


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
