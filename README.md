# NAML — Reproducing the Deep BSDE Method

A reproduction of Han, Jentzen and E, *"Solving High-Dimensional Partial Differential Equations Using Deep Learning"* (PNAS 2018), included in the repository as [`paper.pdf`](paper.pdf).

The goal is to implement the deep BSDE method from scratch and reproduce the paper's results:

- 100-dimensional nonlinear Black–Scholes with default risk (Fig. 1)
- 100-dimensional HJB equation (Fig. 2)
- 100-dimensional Allen–Cahn equation (Fig. 3)
- Hidden-layer ablation on reaction–diffusion PDE (Table 1)

The full work plan, with reference values and implementation order, is in [`PLAN.md`](PLAN.md).

## Layout

```text
.
├── paper.pdf                          # original paper
├── PLAN.md                            # work plan and numerical targets
├── pyproject.toml                     # package metadata (`deep_bsde`)
├── requirements.txt                   # Python dependencies
├── basics/                            # Step 0 stochastic calculus warmups
│   ├── brownian_motion.py             # Brownian motion paths and terminal stats
│   └── sde.py                         # Euler–Maruyama SDE + sub-network test
├── src/
│   └── deep_bsde/                     # core reusable library
│       ├── __init__.py
│       ├── nets.py                    # SubNetwork (p. 11) & ResidualSubNetwork (Table 1)
│       ├── solver.py                  # DeepBSDESolver & training loop (Eq. 4-8, Fig. 4)
│       └── pdes/                      # one module per PDE: (mu, sigma, f, g, config)
│           ├── __init__.py
│           ├── base.py                # SemilinearPDE interface (Eq. 1)
│           ├── heat.py                # Step 2 smoke test
│           ├── black_scholes.py       # Eq. (9)-(11), Fig. 1
│           ├── hjb.py                 # Eq. (12)-(14), Fig. 2
│           ├── allen_cahn.py          # Eq. (15), Fig. 3
│           └── reaction_diffusion.py  # Eq. (19)-(20), Table 1
├── experiments/                       # scripts to run baselines, benchmarks & plots
│   ├── mc_baselines.py                # Step 1: Monte Carlo baselines
│   ├── run_pde.py                     # Steps 2-5: 5-seed runs & convergence plots
│   └── run_ablation.py                # Step 6: Table 1 hidden-layer ablation
└── results/                           # saved metrics and figures (gitignored)
```

## Setup and usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

Run warmup scripts:

```bash
python basics/brownian_motion.py
python basics/sde.py
```

## References

- J. Han, A. Jentzen, W. E, *Solving high-dimensional partial differential equations using deep learning*, PNAS 115(34), 2018.
- Authors' original code: <https://github.com/frankhan91/DeepBSDE>
