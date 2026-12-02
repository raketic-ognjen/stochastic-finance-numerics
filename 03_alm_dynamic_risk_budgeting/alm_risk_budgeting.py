"""
Asset-Liability Management (ALM), Short-Rate Term Structure, and Dynamic Risk Budgeting.

Implements stochastic interest-rate modeling, fixed-income immunization, and
path-dependent capital preservation strategies for Liability-Driven Investing (LDI):
1. Cox-Ingersoll-Ross (CIR) square-root diffusion short-rate simulator with
   exact affine zero-coupon bond pricing P(t, T) = A(t, T) exp(-B(t, T) r_t).
2. Fixed-income cash-flow valuation, Macaulay duration, convexity, and
   two-bond duration-matching immunization.
3. Dynamic risk-budgeting allocators between a Performance-Seeking Portfolio (PSP)
   and a Liability-Hedging Portfolio (LHP / GHP):
   - Constant Proportion Portfolio Insurance (CPPI) with stochastic zero-coupon
     floor discounting.
   - Maximum Drawdown-constrained CPPI (dynamic high-water mark floor).
   - Fixed-mix and deterministic glide-path allocators.
4. Terminal wealth shortfall/surplus risk diagnostics across Monte Carlo scenarios.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd


# =============================================================================
# 1. STOCHASTIC ASSET & COX-INGERSOLL-ROSS (CIR) SHORT-RATE GENERATORS
# =============================================================================


def simulate_gbm_scenarios(
    n_years: float = 10.0,
    n_scenarios: int = 1000,
    mu: float = 0.07,
    sigma: float = 0.15,
    steps_per_year: int = 12,
    s0: float = 100.0,
    return_prices: bool = True,
    seed: Optional[int] = None,
) -> Union[pd.DataFrame, np.ndarray]:
    """
    Simulate Geometric Brownian Motion trajectories or discrete step returns.
    Returns a (n_steps + 1, n_scenarios) DataFrame of prices if return_prices=True,
    or a (n_steps, n_scenarios) DataFrame of periodic returns if return_prices=False.
    """
    rng = np.random.default_rng(seed)
    dt = 1.0 / steps_per_year
    n_steps = int(round(n_years * steps_per_year))

    step_returns = rng.normal(
        loc=mu * dt, scale=sigma * np.sqrt(dt), size=(n_steps, n_scenarios)
    )
    if not return_prices:
        return pd.DataFrame(step_returns, index=range(1, n_steps + 1))

    growth = np.vstack([np.ones((1, n_scenarios)), 1.0 + step_returns])
    prices = s0 * pd.DataFrame(growth, index=range(n_steps + 1)).cumprod()
    return prices


def simulate_cir_rates_and_bonds(
    n_years: float = 10.0,
    n_scenarios: int = 1,
    mean_reversion: float = 0.05,
    long_run_rate: float = 0.03,
    sigma: float = 0.05,
    steps_per_year: int = 12,
    r0: Optional[float] = None,
    output: str = "r",
    seed: Optional[int] = None,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, pd.DataFrame]]:
    """
    Simulate Cox-Ingersoll-Ross (CIR) short-rate trajectories:
        dr_t = a (b - r_t) dt + sigma * sqrt(r_t) dW_t
    and exact affine zero-coupon bond prices P(t, T) = A(t, T) exp(-B(t, T) r_t).

    Parameters:
    - output: 'r' for annualized effective rates, 'p' for zero-coupon bond prices,
              'b' for tuple (rates, prices).
    """
    if output not in {"r", "p", "b"}:
        raise ValueError("Parameter 'output' must be 'r', 'p', or 'b'.")

    rng = np.random.default_rng(seed)
    init_annual = long_run_rate if r0 is None else r0
    r0_cont = float(np.log1p(init_annual))
    b_cont = float(np.log1p(long_run_rate))
    a = float(mean_reversion)

    dt = 1.0 / steps_per_year
    n_steps = int(round(n_years * steps_per_year)) + 1
    shocks = rng.normal(0.0, scale=np.sqrt(dt), size=(n_steps, n_scenarios))

    rates_cont = np.empty_like(shocks)
    rates_cont[0] = r0_cont

    h = np.sqrt(a**2 + 2.0 * sigma**2)

    def _zcb_price(ttm: float, r_inst: np.ndarray) -> np.ndarray:
        if ttm <= 0.0:
            return np.ones_like(r_inst)
        exp_h = np.exp(h * ttm)
        denom = 2.0 * h + (h + a) * (exp_h - 1.0)
        a_term = ((2.0 * h * np.exp((h + a) * ttm / 2.0)) / denom) ** (2.0 * a * b_cont / (sigma**2))
        b_term = (2.0 * (exp_h - 1.0)) / denom
        return a_term * np.exp(-b_term * r_inst)

    prices = np.empty_like(shocks) if output in {"p", "b"} else None
    if prices is not None:
        prices[0] = _zcb_price(n_years, r0_cont)

    for step in range(1, n_steps):
        r_prev = rates_cont[step - 1]
        r_next = np.abs(
            r_prev + a * (b_cont - r_prev) * dt + sigma * np.sqrt(np.maximum(r_prev, 0.0)) * shocks[step]
        )
        rates_cont[step] = r_next
        if prices is not None:
            ttm = max(n_years - step * dt, 0.0)
            prices[step] = _zcb_price(ttm, r_next)

    rates_df = pd.DataFrame(data=np.expm1(rates_cont), index=range(n_steps))
    if output == "r":
        return rates_df

    prices_df = pd.DataFrame(data=prices, index=range(n_steps))
    if output == "p":
        return prices_df
    return rates_df, prices_df


# =============================================================================
# 2. FIXED-INCOME CASH FLOWS, DURATION, CONVEXITY & IMMUNIZATION
# =============================================================================


def present_value(
    cash_flows: Union[pd.Series, pd.DataFrame],
    discount_rate: Union[float, pd.Series],
) -> Union[float, pd.Series]:
    """Compute present value of cash flows indexed by payment period."""
    if not isinstance(cash_flows, (pd.Series, pd.DataFrame)):
        raise TypeError("cash_flows must be a pandas Series or DataFrame.")

    if isinstance(discount_rate, (pd.Series, pd.DataFrame)):
        return pd.Series(
            [float(((1.0 + r) ** (-cash_flows.index)) @ cash_flows) for r in discount_rate],
            index=discount_rate.index,
        )
    return float(((1.0 + float(discount_rate)) ** (-cash_flows.index)) @ cash_flows)


def funding_ratio(
    assets: Union[float, pd.Series, pd.DataFrame],
    liabilities: Union[pd.Series, pd.DataFrame],
    discount_rate: float,
) -> Union[float, pd.Series]:
    """Compute asset-to-liability funding ratio A_0 / PV(L)."""
    pv_liab = present_value(liabilities, discount_rate)
    if isinstance(assets, (pd.Series, pd.DataFrame)):
        return present_value(assets, discount_rate) / pv_liab
    return float(assets) / pv_liab


def bond_cash_flows(
    maturity: float,
    principal: float = 100.0,
    coupon_rate: float = 0.03,
    coupons_per_year: int = 12,
) -> pd.Series:
    """Generate periodic coupon and principal cash flows indexed by coupon period."""
    n_coupons = int(round(maturity * coupons_per_year))
    cf = pd.Series(
        principal * coupon_rate / coupons_per_year,
        index=np.arange(1, n_coupons + 1),
        dtype=float,
    )
    cf.iloc[-1] += principal
    return cf


def bond_price(
    maturity: float,
    principal: float = 100.0,
    coupon_rate: float = 0.03,
    coupons_per_year: int = 12,
    discount_rate: Union[float, pd.DataFrame] = 0.03,
) -> Union[float, pd.DataFrame]:
    """Compute clean coupon bond price under flat yield or dynamic rate scenarios."""
    if isinstance(discount_rate, pd.DataFrame):
        prices = pd.DataFrame(index=discount_rate.index, columns=discount_rate.columns, dtype=float)
        for t in discount_rate.index:
            rem_mat = maturity - t / coupons_per_year
            prices.loc[t] = discount_rate.loc[t].apply(
                lambda r: bond_price(rem_mat, principal, coupon_rate, coupons_per_year, float(r))
            )
        return prices

    if maturity <= 0.0:
        return float(principal * (1.0 + coupon_rate / coupons_per_year))
    cf = bond_cash_flows(maturity, principal, coupon_rate, coupons_per_year)
    return float(present_value(cf, float(discount_rate) / coupons_per_year))


def macaulay_duration(
    flows: Union[pd.Series, pd.DataFrame],
    per_period_rate: float,
) -> Union[float, pd.Series]:
    """Compute Macaulay duration (in periods) of a cash-flow stream."""
    if not isinstance(flows, (pd.Series, pd.DataFrame)):
        raise TypeError("flows must be a pandas Series or DataFrame.")
    dcf = ((1.0 + per_period_rate) ** (-flows.index)) * flows
    return (flows.index * dcf).sum() / dcf.sum()


def bond_convexity(
    flows: Union[pd.Series, pd.DataFrame],
    per_period_rate: float,
) -> Union[float, pd.Series]:
    """Compute discrete-compounding convexity of a cash-flow stream."""
    if not isinstance(flows, (pd.Series, pd.DataFrame)):
        raise TypeError("flows must be a pandas Series or DataFrame.")
    t = flows.index
    dcf = ((1.0 + per_period_rate) ** (-t)) * flows
    return ((t + 1) * t * dcf).sum() / dcf.sum() / ((1.0 + per_period_rate) ** 2)


def match_durations(
    cf_target: pd.Series,
    cf_short: pd.Series,
    cf_long: pd.Series,
    per_period_rate: float,
) -> float:
    """
    Solve for weight w_short in shorter-duration bond such that
    w_short * D_short + (1 - w_short) * D_long = D_target.
    """
    d_t = float(macaulay_duration(cf_target, per_period_rate))
    d_s = float(macaulay_duration(cf_short, per_period_rate))
    d_l = float(macaulay_duration(cf_long, per_period_rate))
    if np.isclose(d_l, d_s):
        raise ValueError("Short and long hedging bonds cannot have identical durations.")
    return (d_l - d_t) / (d_l - d_s)


def bond_total_return(
    prices: Union[pd.Series, pd.DataFrame],
    principal: float,
    coupon_rate: float,
    coupons_per_year: int = 12,
    prices_per_year: int = 12,
) -> pd.DataFrame:
    """Compute periodic total return of a coupon bond assuming coupon reinvestment."""
    df = prices.to_frame("TR") if isinstance(prices, pd.Series) else prices.copy()
    if not isinstance(df, pd.DataFrame):
        raise TypeError("prices must be a pandas Series or DataFrame.")

    coupons = pd.DataFrame(0.0, index=df.index, columns=df.columns)
    t_max = int(df.index.max())
    n_payments = int(coupons_per_year * t_max / prices_per_year)
    if n_payments > 0:
        pay_dates = np.linspace(prices_per_year / coupons_per_year, t_max, n_payments, dtype=int)
        coupons.loc[pay_dates] = principal * coupon_rate / coupons_per_year

    return ((df + coupons) / df.shift(1) - 1.0).dropna()


# =============================================================================
# 3. DYNAMIC RISK BUDGETING & CPPI ALLOCATORS
# =============================================================================


def backtest_two_asset_mix(
    r_psp: pd.DataFrame,
    r_lhp: pd.DataFrame,
    allocator: Callable[..., pd.DataFrame],
    **kwargs: Any,
) -> pd.DataFrame:
    """
    Simulate portfolio returns across T time steps and N scenarios given a
    dynamic allocation rule between Performance-Seeking (PSP) and
    Liability-Hedging (LHP) portfolios.
    """
    if r_psp.shape != r_lhp.shape:
        raise ValueError("r_psp and r_lhp must have identical shapes (T x N).")
    weights_psp = allocator(r_psp, r_lhp, **kwargs)
    if weights_psp.shape != r_psp.shape:
        raise ValueError("Allocator returned weights with incompatible shape.")
    return weights_psp * r_psp + (1.0 - weights_psp) * r_lhp


def fixed_mix_allocator(
    r_psp: pd.DataFrame,
    r_lhp: pd.DataFrame,
    weight_psp: float,
    **kwargs: Any,
) -> pd.DataFrame:
    """Constant-proportion rebalanced allocation to PSP across all scenarios."""
    return pd.DataFrame(data=float(weight_psp), index=r_psp.index, columns=r_psp.columns)


def glidepath_allocator(
    r_psp: pd.DataFrame,
    r_lhp: pd.DataFrame,
    start_weight: float = 1.0,
    end_weight: float = 0.0,
    **kwargs: Any,
) -> pd.DataFrame:
    """Deterministic linear lifecycle glide-path allocation from start_weight to end_weight."""
    n_steps, n_scenarios = r_psp.shape
    path = np.linspace(start_weight, end_weight, n_steps)[:, None]
    weights = np.repeat(path, n_scenarios, axis=1)
    return pd.DataFrame(data=weights, index=r_psp.index, columns=r_psp.columns)


def cppi_floor_allocator(
    psp_returns: pd.DataFrame,
    ghp_returns: pd.DataFrame,
    floor: float,
    zc_prices: pd.DataFrame,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Stochastic-Floor CPPI allocator:
        w_t^{PSP} = clip(m * (V_t - F * P(t, T)) / V_t, 0, 1)
    where the liability floor is discounted dynamically using zero-coupon bond prices.
    """
    if not all(isinstance(x, (pd.Series, pd.DataFrame)) for x in (psp_returns, ghp_returns, zc_prices)):
        raise TypeError("psp_returns, ghp_returns, and zc_prices must be Series or DataFrames.")
    if zc_prices.shape != psp_returns.shape or ghp_returns.shape != psp_returns.shape:
        raise ValueError("psp_returns, ghp_returns, and zc_prices must share identical dimensions.")

    n_steps, n_scenarios = psp_returns.shape
    account_val = np.ones(n_scenarios, dtype=float)
    w_history = pd.DataFrame(index=psp_returns.index, columns=psp_returns.columns, dtype=float)

    for step in range(n_steps):
        floor_val = floor * zc_prices.iloc[step].values
        cushion = (account_val - floor_val) / np.maximum(account_val, 1e-12)
        psp_w = np.clip(multiplier * cushion, 0.0, 1.0)
        ghp_w = 1.0 - psp_w

        account_val = account_val * (
            psp_w * (1.0 + psp_returns.iloc[step].values)
            + ghp_w * (1.0 + ghp_returns.iloc[step].values)
        )
        w_history.iloc[step] = psp_w

    return w_history


def cppi_drawdown_allocator(
    psp_returns: pd.DataFrame,
    ghp_returns: pd.DataFrame,
    max_drawdown: float,
    multiplier: float = 3.0,
) -> pd.DataFrame:
    """
    Maximum Drawdown-constrained CPPI allocator with trailing high-water mark floor:
        F_t = (1 - max_drawdown) * max_{s <= t} V_s.
    """
    n_steps, n_scenarios = psp_returns.shape
    account_val = np.ones(n_scenarios, dtype=float)
    peak_val = np.ones(n_scenarios, dtype=float)
    w_history = pd.DataFrame(index=psp_returns.index, columns=psp_returns.columns, dtype=float)

    for step in range(n_steps):
        floor_val = (1.0 - max_drawdown) * peak_val
        cushion = (account_val - floor_val) / np.maximum(account_val, 1e-12)
        psp_w = np.clip(multiplier * cushion, 0.0, 1.0)
        ghp_w = 1.0 - psp_w

        account_val = account_val * (
            psp_w * (1.0 + psp_returns.iloc[step].values)
            + ghp_w * (1.0 + ghp_returns.iloc[step].values)
        )
        peak_val = np.maximum(peak_val, account_val)
        w_history.iloc[step] = psp_w

    return w_history


def run_cppi_backtest(
    risky_returns: Union[pd.Series, pd.DataFrame],
    safe_returns: Optional[Union[pd.Series, pd.DataFrame]] = None,
    multiplier: float = 3.0,
    initial_wealth: float = 1000.0,
    floor: float = 0.8,
    riskfree_rate: float = 0.03,
    periods_per_year: int = 12,
    max_drawdown: Optional[float] = None,
) -> Dict[str, Any]:
    """Run historical or multi-scenario CPPI backtest with static or drawdown-ratcheting floor."""
    risky_df = risky_returns.to_frame("R") if isinstance(risky_returns, pd.Series) else risky_returns
    n_steps, n_cols = risky_df.shape

    safe_df = pd.DataFrame(index=risky_df.index, columns=risky_df.columns, dtype=float)
    if isinstance(safe_returns, (pd.Series, pd.DataFrame)):
        safe_s = safe_returns.iloc[:, 0] if isinstance(safe_returns, pd.DataFrame) else safe_returns
        for i in range(n_cols):
            safe_df.iloc[:, i] = safe_s.values
        safe_df = safe_df.bfill()
    else:
        safe_df.values[:] = riskfree_rate / periods_per_year

    account_val = np.full(n_cols, initial_wealth, dtype=float)
    floor_val = np.full(n_cols, initial_wealth * floor, dtype=float)
    peak_val = np.full(n_cols, initial_wealth, dtype=float)

    account_hist = pd.DataFrame(index=risky_df.index, columns=risky_df.columns, dtype=float)
    w_hist = pd.DataFrame(index=risky_df.index, columns=risky_df.columns, dtype=float)
    cushion_hist = pd.DataFrame(index=risky_df.index, columns=risky_df.columns, dtype=float)
    floor_hist = pd.DataFrame(index=risky_df.index, columns=risky_df.columns, dtype=float)
    peak_hist = pd.DataFrame(index=risky_df.index, columns=risky_df.columns, dtype=float)

    for step in range(n_steps):
        if max_drawdown is not None:
            peak_val = np.maximum(peak_val, account_val)
            floor_val = peak_val * (1.0 - max_drawdown)

        cushion = (account_val - floor_val) / np.maximum(account_val, 1e-12)
        risky_w = np.clip(multiplier * cushion, 0.0, 1.0)
        safe_w = 1.0 - risky_w

        account_val = account_val * (
            risky_w * (1.0 + risky_df.iloc[step].values) + safe_w * (1.0 + safe_df.iloc[step].values)
        )

        cushion_hist.iloc[step] = cushion
        w_hist.iloc[step] = risky_w
        account_hist.iloc[step] = account_val
        floor_hist.iloc[step] = floor_val
        peak_hist.iloc[step] = peak_val

    risky_wealth = initial_wealth * (1.0 + risky_df).cumprod()
    return {
        "Wealth": account_hist,
        "Risky Wealth": risky_wealth,
        "Risk Budget": cushion_hist,
        "Risky Allocation": w_hist,
        "m": multiplier,
        "start": initial_wealth,
        "floor rate": floor,
        "risky_r": risky_df,
        "safe_r": safe_returns,
        "drawdown": max_drawdown,
        "peak": peak_hist,
        "floor": floor_hist,
    }


def terminal_wealth_stats(
    scenario_returns: pd.DataFrame,
    floor: float = 0.8,
    cap: float = np.inf,
    name: str = "Strategy",
) -> pd.DataFrame:
    """
    Compute terminal wealth distribution metrics across Monte Carlo scenarios,
    including floor breach probability, expected shortfall below floor, and
    expected surplus above cap.
    """
    terminal_wealth = (1.0 + scenario_returns).prod(axis=0)
    breach = terminal_wealth < floor
    reach = terminal_wealth >= cap

    p_breach = float(breach.mean()) if breach.any() else 0.0
    p_reach = float(reach.mean()) if reach.any() else 0.0
    e_short = float((floor - terminal_wealth[breach]).mean()) if breach.any() else np.nan
    e_surplus = float((terminal_wealth[reach] - cap).mean()) if reach.any() else np.nan

    return pd.DataFrame.from_dict(
        {
            "mean": float(terminal_wealth.mean()),
            "std": float(terminal_wealth.std()),
            "p_breach": p_breach,
            "e_short": e_short,
            "p_reach": p_reach,
            "e_surplus": e_surplus,
        },
        orient="index",
        columns=[name],
    )
