import numpy as np
import pytest
import sympy as sp

from contingent_claims_solver import (
    bs_chooser_price,
    bs_european_price,
    bs_gap_price,
    bs_greeks,
    mc_american_lsm,
    mc_chooser_price,
    mc_european_price,
    mc_gap_price,
    price_european_binomial_replication,
    price_european_binomial_rn,
    price_european_fd_pde,
    verify_black_scholes_pde,
)


def test_cross_paradigm_european_convergence():
    """Verify Binomial, Crank-Nicolson PDE, and Variance-Reduced MC match analytical BS."""
    s0, strike, r, sigma, maturity = 100.0, 100.0, 0.05, 0.20, 1.0

    bs_call = bs_european_price(s0, strike, sigma, r, maturity, call=True)
    fd_call = price_european_fd_pde(s0, strike, r, sigma, maturity, theta=0.5, call=True)
    bin_rn_call = price_european_binomial_rn(s0, strike, sigma, r, maturity, n_steps=400, call=True)
    bin_rep_call = price_european_binomial_replication(s0, strike, sigma, r, maturity, n_steps=10, call=True)
    mc_call = mc_european_price(
        s0, strike, r, sigma, maturity, n_paths=100_000, n_steps=50, call=True, seed=42
    )

    assert np.isclose(fd_call, bs_call, atol=1e-3)
    assert np.isclose(bin_rn_call, bs_call, atol=5e-3)
    assert np.isclose(bin_rep_call, bs_call, atol=0.35)
    assert np.isclose(mc_call, bs_call, atol=0.05)


def test_put_call_parity_and_greeks():
    """Verify put-call parity and finite-difference consistency of analytical Greeks."""
    s0, strike, r, sigma, maturity = 105.0, 100.0, 0.04, 0.25, 0.75
    call_p = bs_european_price(s0, strike, sigma, r, maturity, call=True)
    put_p = bs_european_price(s0, strike, sigma, r, maturity, call=False)

    assert np.isclose(call_p - put_p, s0 - strike * np.exp(-r * maturity), atol=1e-10)

    greeks = bs_greeks(s0, strike, sigma, r, maturity, call=True)
    eps = 1e-4
    fd_delta = (
        bs_european_price(s0 + eps, strike, sigma, r, maturity, call=True)
        - bs_european_price(s0 - eps, strike, sigma, r, maturity, call=True)
    ) / (2 * eps)
    assert np.isclose(greeks["delta"], fd_delta, atol=1e-6)


def test_exotic_mc_vs_closed_form():
    """Verify Monte Carlo exotic pricers against closed-form analytical benchmarks."""
    s0, r, sigma = 100.0, 0.05, 0.20

    # Gap Put
    gap_closed = bs_gap_price(s0, payoff_strike=105.0, trigger_strike=95.0, sigma=sigma, r=r, maturity=1.0, call=False)
    gap_mc = mc_gap_price(
        s0, payoff_strike=105.0, trigger_strike=95.0, r=r, sigma=sigma, maturity=1.0,
        n_paths=100_000, n_steps=50, call=False, seed=42
    )
    assert np.isclose(gap_mc, gap_closed, atol=0.08)

    # Chooser Option
    chooser_closed = bs_chooser_price(s0, strike=100.0, sigma=sigma, r=r, t_choice=0.5, maturity=1.0)
    chooser_mc = mc_chooser_price(
        s0, strike=100.0, r=r, sigma=sigma, t_choice=0.5, maturity=1.0,
        n_paths=100_000, n_steps=100, seed=42
    )
    assert np.isclose(chooser_mc, chooser_closed, atol=0.08)


def test_american_put_early_exercise_premium():
    """American put must strictly dominate European put due to early-exercise optionality."""
    s0, strike, r, sigma, maturity = 90.0, 100.0, 0.06, 0.20, 1.0
    euro_put = bs_european_price(s0, strike, sigma, r, maturity, call=False)
    amer_put = mc_american_lsm(
        s0, strike, sigma, r, maturity, n_paths=80_000, n_steps=50, call=False, seed=42
    )
    assert amer_put > euro_put


def test_symbolic_pde_verification():
    """Verify forward contract S - K*exp(-r*(T-t)) satisfies Black-Scholes PDE identically."""
    k_sym, t_mat = sp.symbols("K T")
    r_sym = sp.Symbol("r")
    forward_val = lambda t, s: s - k_sym * sp.exp(-r_sym * (t_mat - t))
    assert verify_black_scholes_pde(forward_val) is True
