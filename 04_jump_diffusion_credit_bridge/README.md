# Jump-Diffusion Dynamics, Self-Exciting Credit Contagion, and CPPI Gap Risk

## 1. Problem to Solve
Pricing crash-sensitive derivatives, modeling clustered corporate default intensities, and quantifying overnight **gap risk** in dynamic portfolio insurance (CPPI) when asset prices and credit spreads experience discontinuous jumps rather than smooth Brownian fluctuations.

## 2. Current Standard Approaches & Limitations
* **Pure Diffusion Models (Black-Scholes GBM / Standard CIR):** Rely on continuous sample paths driven solely by Brownian motion, systematically underpricing deep out-of-the-money downside protection (volatility skew) and underestimating clustered default waves.
* **Continuous-Time CPPI Assumptions:** Standard CPPI theory guarantees solvency preservation ($V_t \ge F_t$) under continuous paths, ignoring discrete-time **gap risk** where a single downward jump exceeding $-1/m$ breaches the floor before rebalancing can occur.

## 3. Added Value & Point-Process Architecture
This module transfers self-exciting and compound Poisson jump-diffusion processes into quantitative risk and fixed-income modeling:
1. **Merton (1976) Jump-Diffusion Engine (`merton_jump_diffusion_price`, `simulate_merton_jump_diffusion`):** Implements exact risk-neutral drift compensation $r - q - \lambda(\mathbb{E}[e^Y] - 1)$ across both Poisson-weighted analytical series expansions and Monte Carlo path simulation.
2. **Self-Exciting Hawkes Default Contagion (`hawkes_expected_credit_spread`, `simulate_hawkes_credit_intensity`):** Models clustered credit events via an exponential Hawkes intensity $\lambda_t = \lambda_0 + \int_0^t \alpha e^{-\beta(t-s)} dN_s$ ($\alpha < \beta$), deriving closed-form expected credit spread term structures that capture inverted crisis curves and mean reversion.
3. **CPPI Gap-Risk Stress Quantification (`evaluate_cppi_jump_gap_risk`):** Evaluates floor-breach probabilities and expected gap shortfalls when discrete downward asset jumps breach the critical threshold $\Delta S / S < -1/m$.

## 4. Verification
Run the jump-diffusion and credit-contagion test suite via:
```bash
pytest test_jump_diffusion_credit.py
```
Tests verify exact convergence to Black-Scholes at $\lambda = 0$, martingale conservation under risk-neutral jump simulation, stationary intensity convergence of the Hawkes contagion kernel, and gap-breach behavior under jump stress.