"""
Jump-Diffusion Dynamics, Self-Exciting Credit Contagion, and CPPI Gap Risk.

Bridges stochastic point-process modeling (Poisson / Hawkes self-exciting kernels)
with quantitative finance applications:
1. Merton (1976) Jump-Diffusion (MJD) analytical series pricing and risk-neutral
   Monte Carlo simulation with martingale drift compensation.
2. Self-exciting Hawkes default-intensity process for clustered credit events
   and closed-form expected credit spread term structures.
3. Discrete-time CPPI gap-risk stress testing under sudden downward asset jumps
   (demonstrating floor breaches when jump magnitude exceeds 1 / multiplier).
"""

from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
from scipy import stats


# =============================================================================
# 1. MERTON JUMP-DIFFUSION (MJD) ANALYTICAL & MONTE CARLO PRICING
# =============================================================================


def _bs_price(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    div_yield: float = 0.0,
    call: bool = True,
) -> float:
    """Internal Black-Scholes-Merton European option formula."""
    if maturity <= 0.0:
        return float(max(s0 - strike, 0.0) if call else max(strike - s0, 0.0))
    sqrt_t = np.sqrt(maturity)
    d1 = (np.log(s0 / strike) + (r - div_yield + 0.5 * sigma**2) * maturity) / (sigma * sqrt_t)
    d2 = d1 - sigma * sqrt_t
    if call:
        return float(
            s0 * np.exp(-div_yield * maturity) * stats.norm.cdf(d1)
            - strike * np.exp(-r * maturity) * stats.norm.cdf(d2)
        )
    return float(
        strike * np.exp(-r * maturity) * stats.norm.cdf(-d2)
        - s0 * np.exp(-div_yield * maturity) * stats.norm.cdf(-d1)
    )


def merton_jump_diffusion_price(
    s0: float,
    strike: float,
    sigma: float,
    r: float,
    maturity: float,
    jump_intensity: float,
    jump_mean: float,
    jump_vol: float,
    div_yield: float = 0.0,
    call: bool = True,
    max_terms: int = 50,
) -> float:
    """
    Analytical Merton (1976) jump-diffusion European option price via Poisson-weighted
    Black-Scholes series expansion:
        dS_t / S_{t-} = (r - q - lambda * k) dt + sigma dW_t + (e^Y - 1) dN_t
    where Y ~ N(jump_mean, jump_vol^2) and k = E[e^Y - 1].
    """
    if jump_intensity == 0.0:
        return _bs_price(s0, strike, sigma, r, maturity, div_yield=div_yield, call=call)

    k = np.exp(jump_mean + 0.5 * jump_vol**2) - 1.0
    lambda_prime = jump_intensity * (1.0 + k)

    price = 0.0
    for n in range(max_terms):
        poisson_weight = np.exp(-lambda_prime * maturity) * ((lambda_prime * maturity) ** n) / math.factorial(n)
        if poisson_weight < 1e-16 and n > lambda_prime * maturity:
            break
        sigma_n = np.sqrt(sigma**2 + (n * jump_vol**2) / maturity)
        r_n = r - div_yield - jump_intensity * k + (n * (jump_mean + 0.5 * jump_vol**2)) / maturity
        price += poisson_weight * _bs_price(s0, strike, sigma_n, r_n, maturity, div_yield=0.0, call=call)

    return float(price)


def simulate_merton_jump_diffusion(
    s0: float,
    r: float,
    sigma: float,
    maturity: float,
    jump_intensity: float,
    jump_mean: float,
    jump_vol: float,
    n_steps: int = 252,
    n_paths: int = 10_000,
    div_yield: float = 0.0,
    seed: Optional[int] = None,
) -> np.ndarray:
    """
    Exact time-step simulation of Merton jump-diffusion trajectories under the
    risk-neutral measure Q, preserving exact martingale drift compensation.
    Returns array of shape (n_steps + 1, n_paths).
    """
    rng = np.random.default_rng(seed)
    dt = maturity / n_steps
    k = np.exp(jump_mean + 0.5 * jump_vol**2) - 1.0
    drift = (r - div_yield - jump_intensity * k - 0.5 * sigma**2) * dt
    vol_sqrt_dt = sigma * np.sqrt(dt)

    z = rng.standard_normal(size=(n_steps, n_paths))
    n_jumps = rng.poisson(jump_intensity * dt, size=(n_steps, n_paths))

    # Conditional on N_{dt} = n, sum_{i=1}^n Y_i ~ N(n * jump_mean, n * jump_vol^2)
    jump_z = rng.standard_normal(size=(n_steps, n_paths))
    compound_jumps = n_jumps * jump_mean + np.sqrt(n_jumps) * jump_vol * jump_z

    log_increments = drift + vol_sqrt_dt * z + compound_jumps
    paths = np.zeros((n_steps + 1, n_paths), dtype=float)
    paths[0] = s0
    paths[1:] = s0 * np.exp(np.cumsum(log_increments, axis=0))
    return paths


def mc_merton_jump_diffusion_price(
    s0: float,
    strike: float,
    r: float,
    sigma: float,
    maturity: float,
    jump_intensity: float,
    jump_mean: float,
    jump_vol: float,
    n_steps: int = 252,
    n_paths: int = 50_000,
    div_yield: float = 0.0,
    call: bool = True,
    seed: Optional[int] = None,
) -> float:
    """Monte Carlo valuation of European options under Merton jump-diffusion dynamics."""
    paths = simulate_merton_jump_diffusion(
        s0=s0,
        r=r,
        sigma=sigma,
        maturity=maturity,
        jump_intensity=jump_intensity,
        jump_mean=jump_mean,
        jump_vol=jump_vol,
        n_steps=n_steps,
        n_paths=n_paths,
        div_yield=div_yield,
        seed=seed,
    )
    payoffs = np.maximum(paths[-1] - strike, 0.0) if call else np.maximum(strike - paths[-1], 0.0)
    return float(np.exp(-r * maturity) * np.mean(payoffs))


# =============================================================================
# 2. HAWKES SELF-EXCITING DEFAULT INTENSITY & CREDIT SPREAD TERM STRUCTURE
# =============================================================================


def hawkes_expected_credit_spread(
    current_intensity: float,
    baseline_intensity: float,
    excitation_alpha: float,
    decay_beta: float,
    tenor: float,
    loss_given_default: float = 0.60,
) -> float:
    """
    Compute annualized reduced-form credit spread s(t, t + tenor) under a univariate
    exponential Hawkes default-contagion intensity:
        lambda_t = lambda_0 + int_0^t alpha * exp(-beta * (t - s)) dN_s
    assuming stationary branching ratio eta = alpha / beta < 1.

    Uses the exact conditional expectation integral:
        E[int_t^{t+tau} lambda_u du | lambda_t]
        = lambda_inf * tau + ((lambda_t - lambda_inf) / (beta - alpha)) * (1 - exp(-(beta - alpha)*tau))
    where lambda_inf = lambda_0 / (1 - alpha / beta).
    """
    if excitation_alpha >= decay_beta:
        raise ValueError("Stability condition violated: excitation_alpha must be strictly less than decay_beta.")
    if tenor <= 0.0:
        return float(loss_given_default * current_intensity)

    net_decay = decay_beta - excitation_alpha
    lambda_inf = baseline_intensity / (1.0 - excitation_alpha / decay_beta)
    integrated_intensity = lambda_inf * tenor + (
        (current_intensity - lambda_inf) / net_decay
    ) * (1.0 - np.exp(-net_decay * tenor))

    return float(loss_given_default * integrated_intensity / tenor)


def simulate_hawkes_credit_intensity(
    baseline_intensity: float,
    excitation_alpha: float,
    decay_beta: float,
    horizon: float = 5.0,
    n_steps: int = 1260,
    n_paths: int = 500,
    seed: Optional[int] = None,
) -> Dict[str, np.ndarray]:
    """
    Simulate self-exciting Hawkes cluster-default intensity trajectories and
    cumulative credit-event counts via exact exponential kernel recursion.
    """
    if excitation_alpha >= decay_beta:
        raise ValueError("Stability condition violated: excitation_alpha must be strictly less than decay_beta.")

    rng = np.random.default_rng(seed)
    dt = horizon / n_steps
    decay_factor = np.exp(-decay_beta * dt)

    intensities = np.zeros((n_steps + 1, n_paths), dtype=float)
    counts = np.zeros((n_steps + 1, n_paths), dtype=int)

    lambda_curr = np.full(n_paths, baseline_intensity, dtype=float)
    intensities[0] = lambda_curr

    for step in range(1, n_steps + 1):
        arrivals = rng.poisson(lambda_curr * dt)
        lambda_curr = baseline_intensity + (lambda_curr - baseline_intensity) * decay_factor + excitation_alpha * arrivals
        intensities[step] = lambda_curr
        counts[step] = counts[step - 1] + arrivals

    return {"intensity": intensities, "cumulative_events": counts}


# =============================================================================
# 3. CPPI GAP-RISK DIAGNOSTICS UNDER JUMP SHOCKS
# =============================================================================


def evaluate_cppi_jump_gap_risk(
    s0: float = 100.0,
    r: float = 0.03,
    sigma: float = 0.15,
    maturity: float = 3.0,
    jump_intensity: float = 0.5,
    jump_mean: float = -0.25,
    jump_vol: float = 0.10,
    floor_pct: float = 0.85,
    multiplier: float = 4.0,
    n_steps: int = 252 * 3,
    n_paths: int = 2000,
    seed: Optional[int] = None,
) -> Dict[str, float]:
    """
    Quantify CPPI gap risk (floor violation frequency and conditional shortfall)
    when the risky asset follows Merton jump-diffusion dynamics.

    In continuous diffusion, CPPI with multiplier m preserves V_t >= F_t almost surely.
    Under downward jumps dS/S < -1/m, discrete rebalancing cannot unwind risky exposure
    fast enough, causing intraday/overnight gap breaches below the discounted floor.
    """
    paths = simulate_merton_jump_diffusion(
        s0=s0,
        r=r,
        sigma=sigma,
        maturity=maturity,
        jump_intensity=jump_intensity,
        jump_mean=jump_mean,
        jump_vol=jump_vol,
        n_steps=n_steps,
        n_paths=n_paths,
        seed=seed,
    )
    risky_returns = paths[1:] / paths[:-1] - 1.0
    dt = maturity / n_steps
    safe_step_ret = np.exp(r * dt) - 1.0

    wealth = np.ones(n_paths, dtype=float)
    min_surplus = np.full(n_paths, np.inf, dtype=float)

    for step in range(n_steps):
        rem_time = maturity - step * dt
        discounted_floor = floor_pct * np.exp(-r * rem_time)
        cushion = (wealth - discounted_floor) / np.maximum(wealth, 1e-12)
        w_risky = np.clip(multiplier * cushion, 0.0, 1.0)
        wealth = wealth * (w_risky * (1.0 + risky_returns[step]) + (1.0 - w_risky) * (1.0 + safe_step_ret))

        next_floor = floor_pct * np.exp(-r * max(rem_time - dt, 0.0))
        min_surplus = np.minimum(min_surplus, wealth - next_floor)

    breached = min_surplus < 0.0
    gap_breach_prob = float(np.mean(breached))
    expected_gap_shortfall = float(np.mean(-min_surplus[breached])) if np.any(breached) else 0.0

    return {
        "gap_breach_probability": gap_breach_prob,
        "expected_gap_shortfall": expected_gap_shortfall,
        "mean_terminal_wealth": float(np.mean(wealth)),
        "critical_jump_threshold": -1.0 / multiplier,
    }
