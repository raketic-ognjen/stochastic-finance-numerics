import numpy as np
import pandas as pd
import pytest

from alm_risk_budgeting import (
    backtest_two_asset_mix,
    bond_cash_flows,
    bond_convexity,
    bond_price,
    cppi_drawdown_allocator,
    cppi_floor_allocator,
    funding_ratio,
    glidepath_allocator,
    macaulay_duration,
    match_durations,
    simulate_cir_rates_and_bonds,
    simulate_gbm_scenarios,
    terminal_wealth_stats,
)


def test_cir_zero_coupon_bond_boundary_and_positivity():
    """Verify CIR short rates stay positive and zero-coupon bond prices converge to 1 at maturity."""
    rates, zc_prices = simulate_cir_rates_and_bonds(
        n_years=5.0,
        n_scenarios=200,
        mean_reversion=0.15,
        long_run_rate=0.04,
        sigma=0.05,
        steps_per_year=12,
        r0=0.03,
        output="b",
        seed=42,
    )
    assert (rates.values >= 0.0).all()
    assert ((zc_prices.values > 0.0) & (zc_prices.values <= 1.0001)).all()
    assert np.allclose(zc_prices.iloc[-1].values, 1.0, atol=1e-6)


def test_bond_duration_matching_immunization():
    """Verify two-bond immunization matches target liability Macaulay duration and funding ratio."""
    ytm_monthly = 0.04 / 12.0
    liabilities = pd.Series([500_000.0, 500_000.0], index=[36, 72])  # 3Y and 6Y obligations

    cf_short = bond_cash_flows(maturity=2.0, principal=100.0, coupon_rate=0.03, coupons_per_year=12)
    cf_long = bond_cash_flows(maturity=10.0, principal=100.0, coupon_rate=0.05, coupons_per_year=12)

    w_short = match_durations(liabilities, cf_short, cf_long, per_period_rate=ytm_monthly)
    assert 0.0 < w_short < 1.0

    d_target = macaulay_duration(liabilities, ytm_monthly)
    d_port = w_short * macaulay_duration(cf_short, ytm_monthly) + (
        1.0 - w_short
    ) * macaulay_duration(cf_long, ytm_monthly)
    assert np.isclose(d_port, d_target, atol=1e-8)

    p_short = bond_price(2.0, 100.0, 0.03, 12, discount_rate=0.04)
    p_long = bond_price(10.0, 100.0, 0.05, 12, discount_rate=0.04)
    assert p_short > 0 and p_long > 0
    assert bond_convexity(cf_long, ytm_monthly) > bond_convexity(cf_short, ytm_monthly)
    assert funding_ratio(1_000_000.0, liabilities, ytm_monthly) > 1.0


def test_cppi_floor_protection_under_stress():
    """Verify CPPI dynamic risk budgeting suppresses floor breaches compared to unhedged PSP."""
    n_years, steps_per_year, n_scenarios = 5.0, 12, 500
    psp_ret = simulate_gbm_scenarios(
        n_years=n_years,
        n_scenarios=n_scenarios,
        mu=0.06,
        sigma=0.22,
        steps_per_year=steps_per_year,
        return_prices=False,
        seed=10,
    )
    _, zc_prices = simulate_cir_rates_and_bonds(
        n_years=n_years,
        n_scenarios=n_scenarios,
        mean_reversion=0.10,
        long_run_rate=0.03,
        sigma=0.03,
        steps_per_year=steps_per_year,
        output="b",
        seed=20,
    )
    # Align zc_prices to step returns
    zc_step = zc_prices.iloc[1:].reset_index(drop=True)
    psp_step = psp_ret.reset_index(drop=True)
    ghp_step = zc_prices.pct_change().dropna().reset_index(drop=True)

    cppi_ret = backtest_two_asset_mix(
        psp_step,
        ghp_step,
        allocator=cppi_floor_allocator,
        floor=0.85,
        zc_prices=zc_step,
        multiplier=3.0,
    )
    stats_psp = terminal_wealth_stats(psp_step, floor=0.85, cap=1.30, name="PSP")
    stats_cppi = terminal_wealth_stats(cppi_ret, floor=0.85, cap=1.30, name="CPPI")

    assert stats_cppi.loc["p_breach", "CPPI"] < stats_psp.loc["p_breach", "PSP"]
    assert stats_cppi.loc["p_reach", "CPPI"] >= 0.0


def test_drawdown_and_glidepath_allocators():
    """Verify drawdown-constrained CPPI and linear glide-path allocators respect bounds."""
    psp_ret = simulate_gbm_scenarios(
        n_years=3.0, n_scenarios=100, mu=0.05, sigma=0.25, steps_per_year=12, return_prices=False, seed=7
    ).reset_index(drop=True)
    safe_ret = pd.DataFrame(0.02 / 12.0, index=psp_ret.index, columns=psp_ret.columns)

    dd_ret = backtest_two_asset_mix(
        psp_ret, safe_ret, allocator=cppi_drawdown_allocator, max_drawdown=0.15, multiplier=3.0
    )
    wealth = (1.0 + dd_ret).cumprod()
    max_dd = ((wealth - wealth.cummax()) / wealth.cummax()).min().min()
    assert max_dd > -0.22  # discrete-time gap bounded tightly around 15% drawdown limit

    gp_weights = glidepath_allocator(psp_ret, safe_ret, start_weight=0.9, end_weight=0.2)
    assert gp_weights.shape == psp_ret.shape
    assert np.allclose(gp_weights.iloc[0], 0.9)
    assert np.allclose(gp_weights.iloc[-1], 0.2)
