# Asset-Liability Management (ALM), Short-Rate Modeling, and Dynamic Risk Budgeting

## 1. Problem to Solve
Dynamic capital allocation for institutional portfolios (insurers, pension funds, and endowment mandates) facing long-dated liabilities under stochastic interest rates, where terminal wealth must exceed a solvency floor $F$ or respect a maximum drawdown ceiling.

## 2. Current Standard Approaches & Limitations
* **Static Fixed-Mix Rebalancing:** Maintains constant risky weights regardless of funding surplus or market drawdowns, exposing the portfolio to severe solvency breaches during equity crashes.
* **Deterministic Glide-Path Strategies:** Reduce risky exposure solely as a deterministic function of calendar time, ignoring realized path-dependent wealth fluctuations.
* **Single-Period Duration Immunization:** Matches first-order parallel yield sensitivities ($D_{\text{assets}} = D_{\text{liabilities}}$), but breaks down under non-parallel yield curve shifts and long-horizon reinvestment risk.

## 3. Added Value & Stochastic LDI Architecture
This module integrates stochastic term-structure modeling with path-dependent dynamic risk budgeting:
1. **Cox-Ingersoll-Ross (CIR) Short-Rate & Zero-Coupon Bond Engine (`simulate_cir_rates_and_bonds`):** Simulates mean-reverting square-root short rates $dr_t = a(b - r_t)dt + \sigma\sqrt{r_t}\,dW_t$ alongside closed-form affine zero-coupon bond prices $P(t, T) = A(t, T)e^{-B(t, T)r_t}$ to mark liabilities to market dynamically.
2. **Stochastic-Floor & Drawdown-Ratcheting CPPI (`cppi_floor_allocator`, `cppi_drawdown_allocator`):** Allocates risk budget dynamically between a Performance-Seeking Portfolio (PSP) and a Liability-Hedging Portfolio (LHP) via $w_t^{\text{PSP}} = \text{clip}\big(m \cdot \frac{V_t - F_t}{V_t},\, 0,\, 1\big)$, where $F_t = F \cdot P(t, T)$ discounts the terminal solvency floor at the prevailing stochastic yield curve or ratchets with trailing high-water marks $F_t = (1 - \text{MDD})\max_{s \le t} V_s$.
3. **Cash-Flow Duration & Convexity Immunization (`match_durations`, `bond_convexity`):** Solves two-bond portfolio weights matching target liability Macaulay duration while quantifying second-order convexity protection.
4. **Scenario Shortfall Diagnostics (`terminal_wealth_stats`):** Evaluates floor breach probability $\mathbb{P}(V_T < F)$, conditional expected shortfall $\mathbb{E}[F - V_T \mid V_T < F]$, and surplus probability across Monte Carlo paths.

## 4. Verification
Run the ALM and dynamic risk-budgeting test suite via:
```bash
pytest test_alm_risk_budgeting.py
```

Tests verify CIR rate positivity and terminal bond convergence $P(T, T) = 1$, exact duration immunization, and tail-risk suppression under stochastic-floor CPPI relative to unhedged equity exposure.