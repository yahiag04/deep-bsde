# Reproduction Results

Comparison of our reproduction against Han, Jentzen, and E (*PNAS* 2018, [`paper.pdf`](paper.pdf)) and [`PLAN.md`](PLAN.md).

## Step 1 — Monte Carlo Baselines (`experiments/mc_baselines.py`)

| Experiment | Paper / Exact | Ours (`100k` paths) | Notes |
| --- | --- | --- | --- |
| HJB Eq. (14), $d=100, T=1, \lambda=1$ | $\approx 4.59$ | `4.5897` | Direct one-shot sampling of $W_T$ |
| Linear Black–Scholes (no default risk), $d=100, T=1$ | $\approx 60.781$ | `60.7823` | Exact GBM without `-R*u` discount (with discount: `59.5754`) |

## Steps 2–5 — Deep BSDE Solver (`experiments/run_pde.py`)

| Experiment | Settings | Paper Target | Ours (`mean ± std`) | Relative Error (Paper vs Ours) | Status |
| --- | --- | --- | --- | --- | --- |
| Heat (smoke test) | $d=100, T=1, N=20$, lr `0.01`, 1500 iter, 1 seed | `2.0000` (exact) | `2.00656` | — vs `0.328%` | Done |
| HJB (Fig. 2 top) | $d=100, T=1, N=20, \lambda=1$, lr `0.01`, 2000 iter, 5 seeds | $\approx 4.59$ | `4.59360 ± 0.00172` | `0.17%` vs `0.080% ± 0.038%` | Done |
| HJB $\lambda$-sweep (Fig. 2 bottom) | $\lambda \in [1, 50]$ | Curve vs MC | — | — | Pending |
| Allen–Cahn (Fig. 3) | $d=100, T=0.3, N=20$, lr `5e-4`, 4000 iter, 5 seeds | $\approx 0.0528$ | — | `0.30%` vs — | Pending |
| Nonlinear Black–Scholes (Fig. 1) | $d=100, T=1, N=40$, lr `0.008`, 6000 iter, 5 seeds | $\approx 57.300$ | — | `0.46%` vs — | Pending |

## Step 6 — Hidden-Layer Ablation (`experiments/run_ablation.py`, Table 1)

| Hidden layers $H$ | Total layers $(H+1)(N-1)$ | Paper Rel. Error | Ours Rel. Error | Status |
| --- | --- | --- | --- | --- |
| 0 | 29 | `2.29%` | — | Pending |
| 1 | 58 | `0.90%` | — | Pending |
| 2 | 87 | `0.60%` | — | Pending |
| 3 | 116 | `0.56%` | — | Pending |
| 4 | 145 | `0.53%` | — | Pending |
