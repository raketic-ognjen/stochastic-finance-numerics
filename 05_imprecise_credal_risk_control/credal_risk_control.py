"""
Imprecise Probabilities, Credal Sets, and Ambiguity-Averse Risk Control.

Addresses epistemic parameter uncertainty in finite-sample quantitative finance
where point estimates (MLE jump intensities, transition probabilities, or tail
frequencies) understate model misspecification risk during regime shifts:
1. Finite-sample credal probability intervals (Wilson score & imprecise Dirichlet
   bounds for rare jump/default events).
2. Credal Hawkes credit spread envelopes across parameter uncertainty sets.
3. Gamma-maximin CPPI multiplier calibration under jump-parameter ambiguity
   (bounding worst-case discrete-time overnight gap breach probability).
4. Exact O(S log S) Interval / Credal Markov Decision Process (IMDP) Bellman
   solver for ambiguity-averse dynamic asset allocation across market regimes.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats as st


# =============================================================================
# 1. FINITE-SAMPLE CREDAL PROBABILITY BOUNDS
# =============================================================================


def wilson_credal_interval(
    k_events: int,
    n_trials: int,
    confidence: float = 0.95,
) -> Tuple[float, float]:
    """
    Construct a credal probability interval [p_lower, p_upper] for a rare
    Bernoulli event (e.g., tail crash or gap jump) from k events in n trials
    using the Wilson score interval, avoiding degenerate [0, 0] bounds when k=0.
    """
    if n_trials <= 0:
        raise ValueError("n_trials must be positive.")
    if not (0 <= k_events <= n_trials):
        raise ValueError("k_events must satisfy 0 <= k_events <= n_trials.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must lie in (0, 1).")

    z = float(st.norm.ppf(0.5 + 0.5 * confidence))
    z2 = z * z
    n = float(n_trials)
    p_hat = float(k_events) / n

    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half_width = (z / denom) * np.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * n)) / n)

    p_low = 0.0 if k_events == 0 else max(0.0, center - half_width)
    p_high = 1.0 if k_events == n_trials else min(1.0, center + half_width)
    return float(p_low), float(p_high)


def imprecise_dirichlet_bounds(
    counts: Sequence[int],
    prior_strength: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Walley's Imprecise Dirichlet Model (IDM) lower and upper probability bounds
    [c_i / (N + s), (c_i + s) / (N + s)] for multinomial regime frequencies.
    """
    c = np.asarray(counts, dtype=float)
    if np.any(c < 0) or c.size == 0:
        raise ValueError("counts must be a non-empty sequence of non-negative integers.")
    if prior_strength <= 0.0:
        raise ValueError("prior_strength s must be strictly positive.")

    n_total = float(np.sum(c))
    denom = n_total + float(prior_strength)
    p_lower = c / denom
    p_upper = (c + float(prior_strength)) / denom
    return p_lower, p_upper


# =============================================================================
# 2. CREDAL HAWKES CREDIT SPREAD ENVELOPES
# =============================================================================


def _hawkes_spread_point(
    current_intensity: float,
    baseline_intensity: float,
    excitation_alpha: float,
    decay_beta: float,
    tenor: float,
    lgd: float,
) -> float:
    """Analytical reduced-form spread under exponential Hawkes self-excitation."""
    if decay_beta <= excitation_alpha:
        raise ValueError("Stationarity requires decay_beta > excitation_alpha.")
    if tenor <= 0.0:
        raise ValueError("tenor must be strictly positive.")

    kappa = decay_beta - excitation_alpha
    lambda_inf = (decay_beta * baseline_intensity) / kappa
    integrated_intensity = lambda_inf * tenor + (current_intensity - lambda_inf) * (
        1.0 - np.exp(-kappa * tenor)
    ) / kappa
    return float(lgd * integrated_intensity / tenor)


def hawkes_credit_spread_credal_envelope(
    current_intensity: float,
    baseline_bounds: Tuple[float, float],
    alpha_bounds: Tuple[float, float],
    beta_bounds: Tuple[float, float],
    tenor: float = 5.0,
    lgd: float = 0.60,
) -> Dict[str, float]:
    """
    Evaluate lower and upper expected credit spread bounds [s_lower, s_upper]
    over a hyper-rectangular credal set of Hawkes contagion parameters:
    (lambda_0, alpha, beta) in [l0_min, l0_max] x [a_min, a_max] x [b_min, b_max].
    """
    if beta_bounds[0] <= alpha_bounds[1]:
        raise ValueError("Uniform stationarity across credal set requires beta_min > alpha_max.")

    spreads = []
    for l0 in baseline_bounds:
        for a in alpha_bounds:
            for b in beta_bounds:
                spreads.append(
                    _hawkes_spread_point(current_intensity, l0, a, b, tenor, lgd)
                )

    s_min = float(min(spreads))
    s_max = float(max(spreads))
    s_mid = _hawkes_spread_point(
        current_intensity,
        0.5 * sum(baseline_bounds),
        0.5 * sum(alpha_bounds),
        0.5 * sum(beta_bounds),
        tenor,
        lgd,
    )
    return {
        "spread_lower": s_min,
        "spread_midpoint": float(s_mid),
        "spread_upper": s_max,
        "epistemic_width": float(s_max - s_min),
    }


# =============================================================================
# 3. GAMMA-MAXIMIN CPPI MULTIPLIER CALIBRATION UNDER JUMP AMBIGUITY
# =============================================================================


def _single_jump_gap_probability(
    jump_intensity: float,
    jump_mean: float,
    jump_vol: float,
    multiplier: float,
    horizon_years: float,
) -> float:
    """
    Analytical probability that at least one Poisson jump event within
    horizon_years produces a relative drop exceeding the critical CPPI
    threshold -1 / m (i.e., exp(J) - 1 < -1 / m  <=>  J < ln(1 - 1/m)).
    """
    if multiplier <= 1.0:
        return 0.0
    if jump_intensity <= 0.0:
        return 0.0

    critical_log_jump = float(np.log(1.0 - 1.0 / multiplier))
    if jump_vol <= 1e-12:
        p_tail = 1.0 if jump_mean < critical_log_jump else 0.0
    else:
        p_tail = float(st.norm.cdf((critical_log_jump - jump_mean) / jump_vol))

    # Thinning of a Poisson process with rate lambda * p_tail
    effective_rate = jump_intensity * p_tail
    return float(1.0 - np.exp(-effective_rate * horizon_years))


def credal_cppi_gap_bounds(
    jump_intensity_bounds: Tuple[float, float],
    jump_mean_bounds: Tuple[float, float],
    jump_vol_bounds: Tuple[float, float],
    multiplier: float,
    horizon_years: float = 1.0,
) -> Dict[str, float]:
    """
    Compute lower and upper discrete-time CPPI gap-breach probability bounds
    across an epistemic credal box for Merton jump parameters:
    lambda in [lam_min, lam_max], mu_J in [mu_min, mu_max], sigma_J in [sig_min, sig_max].
    """
    probs = []
    for lam in jump_intensity_bounds:
        for mu_j in jump_mean_bounds:
            for sig_j in jump_vol_bounds:
                probs.append(
                    _single_jump_gap_probability(lam, mu_j, sig_j, multiplier, horizon_years)
                )

    p_low = float(min(probs))
    p_high = float(max(probs))
    p_mid = _single_jump_gap_probability(
        0.5 * sum(jump_intensity_bounds),
        0.5 * sum(jump_mean_bounds),
        0.5 * sum(jump_vol_bounds),
        multiplier,
        horizon_years,
    )
    return {
        "gap_prob_lower": p_low,
        "gap_prob_midpoint": float(p_mid),
        "gap_prob_upper": p_high,
        "epistemic_ambiguity_gap": float(p_high - p_low),
    }


def calibrate_gamma_maximin_cppi_multiplier(
    max_tolerable_gap_prob: float,
    jump_intensity_bounds: Tuple[float, float],
    jump_mean_bounds: Tuple[float, float],
    jump_vol_bounds: Tuple[float, float],
    horizon_years: float = 1.0,
    m_min: float = 1.0,
    m_max: float = 8.0,
    n_grid: int = 141,
) -> Dict[str, float]:
    """
    Gamma-maximin (ambiguity-averse) calibration of the CPPI risk multiplier m:
    selects the largest multiplier m such that the UPPER credal probability of
    an overnight gap breach remains bounded by max_tolerable_gap_prob, and
    contrasts it against naive plug-in (midpoint) calibration.
    """
    if not (0.0 < max_tolerable_gap_prob < 1.0):
        raise ValueError("max_tolerable_gap_prob must lie in (0, 1).")

    grid = np.linspace(m_min, m_max, n_grid)
    robust_m = float(m_min)
    naive_m = float(m_min)

    for m in grid:
        bounds = credal_cppi_gap_bounds(
            jump_intensity_bounds, jump_mean_bounds, jump_vol_bounds, float(m), horizon_years
        )
        if bounds["gap_prob_upper"] <= max_tolerable_gap_prob:
            robust_m = float(m)
        if bounds["gap_prob_midpoint"] <= max_tolerable_gap_prob:
            naive_m = float(m)

    robust_diag = credal_cppi_gap_bounds(
        jump_intensity_bounds, jump_mean_bounds, jump_vol_bounds, robust_m, horizon_years
    )
    naive_diag = credal_cppi_gap_bounds(
        jump_intensity_bounds, jump_mean_bounds, jump_vol_bounds, naive_m, horizon_years
    )
    return {
        "robust_multiplier_gamma_maximin": robust_m,
        "naive_multiplier_midpoint": naive_m,
        "multiplier_haircut": float(naive_m - robust_m),
        "robust_upper_breach_prob": robust_diag["gap_prob_upper"],
        "naive_true_worst_case_breach_prob": naive_diag["gap_prob_upper"],
    }


# =============================================================================
# 4. IMPRECISE MARKOV DECISION PROCESS (IMDP) VALUE ITERATION
# =============================================================================


def _worst_case_credal_expectation(
    value_vec: np.ndarray,
    p_lower: np.ndarray,
    p_upper: np.ndarray,
) -> float:
    """
    Exact O(S log S) minimization of sum_j p_j V_j subject to:
        p_lower[j] <= p_j <= p_upper[j]  and  sum_j p_j = 1.
    Assigns maximum permissible probability mass to states with lowest continuation
    value V_j until the total probability budget of 1.0 is exhausted.
    """
    if np.sum(p_lower) > 1.0 + 1e-12 or np.sum(p_upper) < 1.0 - 1e-12:
        raise ValueError("Infeasible credal probability interval: sum(p_lower) <= 1 <= sum(p_upper) violated.")

    order = np.argsort(value_vec)  # ascending continuation value (worst states first)
    p_alloc = p_lower.copy()
    remaining_mass = max(0.0, 1.0 - float(np.sum(p_alloc)))

    for idx in order:
        if remaining_mass <= 1e-15:
            break
        slack = max(0.0, float(p_upper[idx] - p_alloc[idx]))
        add = min(slack, remaining_mass)
        p_alloc[idx] += add
        remaining_mass -= add

    return float(p_alloc @ value_vec)


def imdp_value_iteration(
    rewards: np.ndarray,
    transition_lower: np.ndarray,
    transition_upper: np.ndarray,
    gamma: float = 0.95,
    tol: float = 1e-9,
    max_iter: int = 1000,
) -> Dict[str, np.ndarray]:
    """
    Solve an infinite-horizon discounted Imprecise Markov Decision Process (IMDP)
    under rectangular credal transition sets via Gamma-maximin Bellman iteration:
        V*(s) = max_{a in A} [ R(s, a) + gamma * min_{P(.|s,a) in K(s,a)} E_P[V*(s')] ]

    Parameters
    ----------
    rewards : np.ndarray of shape (n_states, n_actions)
        Immediate reward R(s, a) for taking allocation action a in regime s.
    transition_lower : np.ndarray of shape (n_states, n_actions, n_states)
        Lower transition probability bounds P_lower(s' | s, a).
    transition_upper : np.ndarray of shape (n_states, n_actions, n_states)
        Upper transition probability bounds P_upper(s' | s, a).
    """
    r_mat = np.asarray(rewards, dtype=float)
    p_low = np.asarray(transition_lower, dtype=float)
    p_high = np.asarray(transition_upper, dtype=float)

    if r_mat.ndim != 2:
        raise ValueError("rewards must have shape (n_states, n_actions).")
    n_states, n_actions = r_mat.shape
    if p_low.shape != (n_states, n_actions, n_states) or p_high.shape != (n_states, n_actions, n_states):
        raise ValueError("transition bounds must have shape (n_states, n_actions, n_states).")
    if not (0.0 <= gamma < 1.0):
        raise ValueError("Discount factor gamma must lie in [0, 1).")

    v = np.zeros(n_states, dtype=float)
    policy = np.zeros(n_states, dtype=int)

    for _ in range(max_iter):
        v_next = np.empty_like(v)
        for s in range(n_states):
            q_vals = np.empty(n_actions, dtype=float)
            for a in range(n_actions):
                worst_ev = _worst_case_credal_expectation(v, p_low[s, a], p_high[s, a])
                q_vals[a] = r_mat[s, a] + gamma * worst_ev
            best_a = int(np.argmax(q_vals))
            policy[s] = best_a
            v_next[s] = q_vals[best_a]

        if np.max(np.abs(v_next - v)) < tol:
            v = v_next
            break
        v = v_next

    return {"value": v, "policy": policy}


def build_empirical_regime_credal_transitions(
    returns: pd.Series,
    vol_window: int = 21,
    stress_quantile: float = 0.80,
    ambiguity_radius: float = 0.05,
) -> Dict[str, np.ndarray]:
    """
    Classify daily returns into two regimes (0 = Calm, 1 = Stress/Jump) based on
    rolling volatility exceeding stress_quantile, estimate empirical transition
    probabilities, and construct an epistemic credal interval box around them.
    """
    r = returns.dropna()
    rolling_vol = r.rolling(vol_window).std().dropna()
    threshold = float(rolling_vol.quantile(stress_quantile))
    states = (rolling_vol > threshold).astype(int).values

    counts = np.zeros((2, 2), dtype=float)
    for t in range(len(states) - 1):
        counts[states[t], states[t + 1]] += 1.0

    row_sums = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    p_hat = counts / row_sums
    p_lower = np.clip(p_hat - ambiguity_radius, 0.0, 1.0)
    p_upper = np.clip(p_hat + ambiguity_radius, 0.0, 1.0)

    return {
        "p_empirical": p_hat,
        "p_lower": p_lower,
        "p_upper": p_upper,
        "vol_threshold_daily": np.array([threshold]),
    }
