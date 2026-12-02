# Robust Portfolio Allocation, Covariance Shrinkage, and Tail-Risk Analytics

## 1. Problem to Solve
Construction of stable multi-asset portfolio weights and downside risk bounds when expected returns and covariance matrices are estimated from finite, noisy historical return series exhibiting skewness and excess kurtosis.

## 2. Current Standard Approaches & Limitations
* **Sample Mean-Variance Optimization (Markowitz):** Acts as an estimation-error maximizer; extreme sample return outliers produce concentrated, unstable corner solutions that degrade severely out-of-sample.
* **Sample Covariance Inversion:** Ill-conditioned when the sample-to-asset ratio $T/N$ is small, amplifying estimation noise into portfolio weights.
* **Gaussian Value-at-Risk (VaR):** Assumes symmetric normal return tails, systematically underestimating downside loss severity during liquidity shocks and crash regimes.

## 3. Added Value & Mathematical Formulation
This module replaces fragile plug-in estimates with shrinkage regularization, Bayesian view blending, and risk-budgeted allocation:
1. **Covariance Regularization (`constant_correlation_covariance`, `shrinkage_covariance`):** Shrinks the noisy sample covariance matrix $\hat{\Sigma}$ toward the structured Elton-Gruber constant-correlation target $\Sigma_{\text{CC}}$ via $\Sigma^* = \delta \Sigma_{\text{CC}} + (1 - \delta)\hat{\Sigma}$, improving conditioning prior to quadratic optimization.
2. **Bayesian View Integration (`black_litterman_posterior`):** Combines reverse-optimized CAPM equilibrium returns $\Pi = \delta \Sigma w_{\text{mkt}}$ with subjective investor views $P\mu = Q + \varepsilon$, $\varepsilon \sim \mathcal{N}(0, \Omega)$, yielding closed-form posterior moments $(\mu_{\text{BL}}, \Sigma_{\text{BL}})$.
3. **Risk-Based & Concentration-Bounded Allocators (`equal_risk_contribution_weights`, `weight_maximum_diversification`, `weight_mvp_enc`):** Eliminates expected-return estimation sensitivity by equalizing marginal risk contributions $w_i (\Sigma w)_i / (w^\top \Sigma w) = 1/N$, maximizing the Choueifaty-Coignard diversification ratio, or enforcing a lower bound on the Effective Number of Constituents $\text{ENC}(w) = (\sum_i w_i^2)^{-1}$.
4. **Higher-Moment Tail Risk (`value_at_risk`, `conditional_var_historic`):** Incorporates sample skewness and excess kurtosis via the fourth-order Cornish-Fisher expansion alongside empirical Expected Shortfall (CVaR).

## 4. Verification
Run the portfolio and tail-risk test suite via:
```bash
pytest test_portfolio_allocation.py
```
Tests verify exact risk-contribution parity, ENC concentration bounds, positive-definiteness of shrinkage estimators, Black-Litterman posterior tilts, and higher tail-risk sensitivity under negatively skewed crash regimes.