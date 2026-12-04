# Plan: reproducing Han–Jentzen–E, "Solving High-Dimensional PDEs Using Deep Learning"

## Context
`~/NAML` contains only `paper.pdf`. You're reproducing the deep BSDE method and its four results: the HJB equation (Fig. 2), Allen–Cahn (Fig. 3), nonlinear Black–Scholes with default risk (Fig. 1), and the hidden-layer ablation (Table 1). You're new to PDEs and stochastic calculus, and this is a learning project. So **you write the solver**. I explain the math, check your derivations and help debug when you ask. The order below runs from the easiest result to check to the hardest. Each step has a known number you should hit before moving on.

## The idea in one paragraph
Each PDE has the form (1): a time derivative, plus a diffusion term set by σ, plus a drift term set by μ, plus a nonlinear term f, with the value at the final time T given by g. To use the method on an equation, you only need to **identify μ, σ, f and g**. The method works in three steps:
1. Simulate random paths X_t (Eq. 4, the Euler–Maruyama scheme).
2. Start from a guess for u(0,ξ), which is trainable. March it forward along each path with Eq. (5). The unknown gradient term σᵀ∇u at each time step comes from a small neural network, one per step.
3. The loss is the mismatch between the marched value and g(X_T) (Eq. 8). Once training succeeds, the learned starting value θ_u0 **is the answer**.

## Steps

### 0. The minimum theory to learn (about 1–2 days)
- Brownian motion: increments ΔW ~ N(0, Δt·I). Euler–Maruyama simulation of an SDE.
- Itô's formula: you only need it to see where Eq. (3) comes from. The extra ½Tr(σσᵀ Hess u) term is the key point.
- The PDE↔BSDE link (Eq. 18: Y_t = u(t,X_t), Z_t = σᵀ∇u). Treat it as a black box.
- Exercise: for each of the 4 equations, write down μ, σ, f and g in the form of (1). Allen–Cahn first needs the time flip t → T−t. Send me your answers and I'll check them.

### 1. Monte Carlo baselines (no neural network yet)
These give you the ground truth, and they test your path simulation on its own.
- HJB, Eq. (14): u(0,0) = −(1/λ)·ln E[exp(−λ g(√2 W_T))] with d=100, T=1. You should get **≈ 4.59 at λ=1** and match the red curve in Fig. 2 (bottom) for λ ∈ [1, 50].
- Black–Scholes **without** default risk (the linear case): you should get **≈ 60.781**.

### 2. Shared deep BSDE solver, tested on the easiest case
- One solver that takes (μ, σ, f, g, T, N, d, ξ) and the network settings.
- Architecture (p. 11): one subnetwork per time step t_1…t_{N−1}. Each subnetwork has layers d → d+10 → d+10 → d, with ReLU and batch norm after each linear layer. θ_u0 is a scalar and θ_∇u0 a vector, both trainable. Use Adam with batch size 64.
- Smoke test: the heat equation (f=0, μ=0, σ=√2·I). Its exact u(0,ξ) is a plain Monte Carlo expectation of g, so you can compare directly. Debug at d=1–2 first, then go to d=100.

### 3. HJB (Fig. 2)
d=100, λ=1, T=1, N=20, lr=0.01, 2000 iterations, 5 seeds. Target: relative error **~0.17%** against the result from step 1. Then sweep λ to reproduce Fig. 2 (bottom).

### 4. Allen–Cahn (Fig. 3)
d=100, T=0.3, N=20, lr=5e-4, 4000 iterations. Target: u(0.3, 0) **≈ 0.0528**, relative error ~0.30%. For Fig. 3 (bottom), rerun with several values of T in (0, 0.3].

### 5. Black–Scholes with default risk (Fig. 1)
d=100, ξ=(100,…,100), T=1, N=40, lr=0.008, 6000 iterations, with the parameters given on p. 5. Target: **≈ 57.300**, relative error ~0.46%. Initialize θ_u0 near the right scale. Fig. 1 starts at about 45.

### 6. Hidden-layer ablation (Table 1): the most expensive step
Eq. (19)–(20) with κ=1.6, λ=0.1, T=1, N=30. Residual subnetworks of width d, with H = 0…4 hidden layers. Train for 40k iterations: lr 0.01 for the first half, then 0.001. The exact solution u* is known, so the reference is free. Targets: 2.29%, 0.90%, 0.60%, 0.56% and 0.53%. Check: (H+1)(N−1) gives the "number of layers" row (29, 58, …).
Compute: 5 configurations × 5 seeds × 40k iterations. Run 1 seed at reduced iterations first.

## Gaps in the paper (decide these yourself and write down your choice)
- ξ for Table 1 is not stated (likely 0).
- The initialization range for θ_u0 and θ_∇u0 is not stated.
- The size of the evaluation batch is not stated.
- The batch-norm details are not stated.
- Runtimes were measured on a 2017 MacBook. Don't try to match them, only the accuracy.
- The authors' code is at github.com/frankhan91/DeepBSDE. Use it **after** your own attempt, to resolve these gaps or to debug.

## Setup (my suggestions; your call)
- PyTorch is fine. The paper used TensorFlow, but the framework doesn't matter for the results.
- Keep the code small: one solver file, one small definition per equation (μ, σ, f, g, settings), and one script that runs 5 seeds and saves the curves and plots.

## Verification
Each step counts as done when the mean ± std over 5 seeds matches the target above within a reasonable margin, and your convergence plot looks like the paper's figure. Record your numbers next to the paper's in a results table.
