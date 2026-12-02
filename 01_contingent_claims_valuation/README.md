# Contingent Claims Valuation: PDE, Lattice, and Variance-Reduced Monte Carlo

## 1. Problem to Solve
Accurate valuation and risk sensitivity estimation ($\Delta, \Gamma, \Theta, \mathcal{V}$) for European, path-dependent exotic (Asian, Chooser, Gap, Compound), and early-exercise (American) contingent claims when closed-form analytical solutions do not exist or break down under boundary constraints.

## 2. Current Standard Approaches & Limitations
* **Analytical Closed-Form Formulas (Black-Scholes-Merton):** Exact and instantaneous, but restricted to constant-parameter diffusion dynamics and standard boundary conditions; unavailable for arithmetic-average Asian or American put contracts.
* **Naive Monte Carlo Simulation:** Flexible for path-dependent payoffs, but suffers from slow $O(1/\sqrt{N})$ convergence and high estimator variance when computing hedging sensitivities.
* **Explicit Finite-Difference Grids:** Fast per step, but subject to strict Courant-Friedrichs-Lewy (CFL) stability constraints ($\Delta \tau / \Delta y^2 \le 0.5$) that force prohibitively small time steps.

## 3. Added Value & Numerical Architecture
This module unifies four complementary numerical and symbolic engines under a single benchmarked framework:
1. **Unconditionally Stable Tridiagonal PDE Solver (`price_european_fd_pde`):** Transforms the Black-Scholes PDE into the standard heat equation in log-moneyness coordinates $y = \ln(S/K)$ and solves the resulting banded system via a $\theta$-scheme (Crank-Nicolson at $\theta = 0.5$) using `scipy.linalg.solve_banded` in $O(M)$ per step.
2. **Variance-Reduced Monte Carlo & Longstaff-Schwartz LSM (`mc_*`):** Combines antithetic variates and moment matching to suppress sampling variance, paired with backward least-squares regression (`mc_american_lsm`) to approximate the conditional continuation surface $\mathbb{E}[V_{t+1} \mid S_t]$ for optimal early exercise.
3. **Dynamic Portfolio Replication Lattice (`replicate_contingent_claim`):** Explicitly solves the single-period hedging portfolio weights at every node, bridging discrete-time no-arbitrage theory with continuous-time PDE limits.
4. **Symbolic Stochastic Calculus Verification (`ito_1d`, `ito_2d_correlated`, `verify_black_scholes_pde`):** Automates Itô drift-diffusion expansions for correlated processes and algebraically verifies PDE satisfaction prior to numerical discretization.

## 4. Verification
Run the cross-paradigm benchmark suite via:
```bash
pytest test_contingent_claims.py
```
The test suite confirms numerical agreement across Crank-Nicolson PDE, arbitrary-precision binomial expansion, and variance-reduced Monte Carlo against closed-form Black-Scholes benchmarks, while verifying the early-exercise premium of American puts.
