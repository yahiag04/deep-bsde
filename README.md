# NAML — Reproducing the Deep BSDE Method

A reproduction of Han, Jentzen and E, *"Solving High-Dimensional Partial Differential Equations Using Deep Learning"* (PNAS 2018), included in the repository as [`paper.pdf`](paper.pdf).

The goal is to implement the deep BSDE method from scratch and reproduce the paper's results:

- 100-dimensional HJB equation (Fig. 2)
- Allen–Cahn equation (Fig. 3)
- nonlinear Black–Scholes with default risk (Fig. 1)
- hidden-layer ablation (Table 1)

## Current status

The project is at an early stage (stochastic calculus basics). So far it contains:

- `examples/brownian_motion.py`: simulates M = 1000 Brownian motion paths on [0, 1] with N = 100 steps (increments ΔW ~ N(0, Δt)), prints the mean and variance of W_T (expected ≈ 0 and ≈ 1), and plots the first 5 paths.

The full work plan, with the reference values to hit at each step, is in [`PLAN.md`](PLAN.md).

## Layout

```
.
├── paper.pdf                  # original paper
├── PLAN.md                    # work plan and numerical targets
├── requirements.txt           # Python dependencies
└── examples/
    └── brownian_motion.py     # Brownian motion simulation
```

## Setup and usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python examples/brownian_motion.py
```

## References

- J. Han, A. Jentzen, W. E, *Solving high-dimensional partial differential equations using deep learning*, PNAS 115(34), 2018.
- Authors' original code: <https://github.com/frankhan91/DeepBSDE>
