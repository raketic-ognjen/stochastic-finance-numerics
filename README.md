# Stochastic Finance Numerics: Valuation, Robust Allocation, ALM, and Jump-Diffusion Risk

A modular quantitative finance library built around concrete mathematical modeling problems, comparing standard baseline formulations against numerically stable, tail-aware, and jump-consistent methods.

## Repository Architecture

| Module | Core Problem | Standard Bottleneck | Numerical & Mathematical Solution |
| :--- | :--- | :--- | :--- |
| **[`01_contingent_claims_valuation`](./01_contingent_claims_valuation)** | Valuation & Greeks of European, exotic, and American options | Slow $O(1/\sqrt{N})$ naive MC convergence; CFL instability in explicit PDE grids | Unconditionally stable Crank-Nicolson banded PDE solver, variance-reduced MC, Longstaff-Schwartz LSM, and symbolic `SymPy` Itô verification |
| **[`02_robust_portfolio_allocation`](./02_robust_portfolio_allocation)** | Multi-asset portfolio weights & tail risk under estimation error | Sample Markowitz error maximization; Gaussian VaR tail underestimation | Elton-Gruber shrinkage covariance, Black-Litterman Bayesian blending, Risk Parity (ERC), ENC-constrained MVP, and Cornish-Fisher VaR / CVaR |
| **[`03_alm_dynamic_risk_budgeting`](./03_alm_dynamic_risk_budgeting)** | Dynamic liability coverage & floor protection under stochastic rates | Static fixed-mix drawdowns; first-order duration mismatch | Cox-Ingersoll-Ross (CIR) affine short-rate & ZCB model, two-bond duration immunization, and stochastic-floor / drawdown CPPI |
| **[`04_jump_diffusion_credit_bridge`](./04_jump_diffusion_credit_bridge)** | Discontinuous market shocks, clustered defaults, and CPPI gap risk | Continuous Brownian paths miss crash skew, default waves, and gap breaches | Merton jump-diffusion pricing & simulation, self-exciting Hawkes credit spread term structures, and CPPI jump gap-risk diagnostics |

## Quickstart & Testing
```bash
pip install numpy scipy pandas plotly sympy pytest requests beautifulsoup4
pytest
