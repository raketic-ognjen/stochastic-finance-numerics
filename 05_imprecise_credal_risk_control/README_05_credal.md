# Module 05: Imprecise Probabilities, Credal Sets & Ambiguity-Averse Risk Control

## 1. Problem to Solve
Quantitative risk models rely on parameters estimated from finite, noisy historical windows—such as rare crash probabilities, Hawkes default-contagion intensities, and regime transition matrices. Treating point estimates as exact truth exposes institutional portfolios to severe model misspecification during regime shifts.

## 2. Standard Bottlenecks
* **Zero-Event Degeneracy:** When no extreme gap event occurs in a 252-day estimation window ($k = 0$), maximum likelihood assigns $\hat{p} = 0$, creating an illusion of zero tail risk.
* **Plug-In Multiplier Overconfidence:** Calibrating a CPPI risk multiplier $m$ from midpoint jump parameters ignores epistemic uncertainty, allowing true worst-case overnight gap breach probabilities to exceed institutional risk limits.
* **Point-Transition MDP Fragility:** Classical Markov Decision Processes assume exact regime transition probabilities, leading to abrupt policy over-commitment when transition estimates are noisy.

## 3. Mathematical & Numerical Implementation (`credal_risk_control.py`)
* **Finite-Sample Credal Bounds:** Wilson score intervals (`wilson_credal_interval`) and Walley's Imprecise Dirichlet Model (`imprecise_dirichlet_bounds`) for non-degenerate tail event probability bounds.
* **Credal Hawkes Spread Envelopes:** Evaluates lower and upper expected credit spread term structures across hyper-rectangular parameter uncertainty sets (`hawkes_credit_spread_credal_envelope`).
* **$\Gamma$-Maximin CPPI Multiplier Calibration:** Solves for the largest risk multiplier $m^*$ whose upper credal gap-breach probability satisfies $\overline{P}_{\text{breach}}(m^*) \le \epsilon$ (`calibrate_gamma_maximin_cppi_multiplier`).
* **Exact $O(S \log S)$ IMDP Bellman Solver:** Solves infinite-horizon discounted Imprecise Markov Decision Processes under rectangular credal transition polytopes (`imdp_value_iteration`) using exact worst-case probability mass allocation.
