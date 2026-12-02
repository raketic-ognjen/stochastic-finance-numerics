"""
Robust Portfolio Allocation, Covariance Shrinkage, and Tail-Risk Analytics.

Implements quantitative portfolio construction and risk diagnostics designed to
mitigate estimation error and non-Gaussian return distributions:
1. Higher-moment performance & downside risk metrics (Cornish-Fisher VaR,
   Historical CVaR/Expected Shortfall, Semideviation, Sortino, Max Drawdown).
2. Covariance matrix regularization (Elton-Gruber Constant Correlation and
   convex shrinkage estimators).
3. Bayesian view integration (Black-Litterman posterior moments with He-Litterman
   proportional prior uncertainty).
4. Risk-based & constrained optimization (Equal Risk Contribution / Risk Parity,
   Maximum Diversification Portfolio, and Effective Number of Constituents
   regularized Minimum Variance).
5. Rolling-window out-of-sample backtesting and return-based style analysis.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import bs4 as bs
import numpy as np
import numpy.linalg as la
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
from scipy import optimize as sco
from scipy import stats as st


# =============================================================================
# 1. RETURN ANNUALIZATION & DISTRIBUTION DIAGNOSTICS
# =============================================================================


def annualized_return(
    returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int = 252,
    compounded: bool = False,
) -> Union[float, pd.Series]:
    """Compute annualized arithmetic or geometric (compounded) return."""
    if compounded:
        return (1.0 + returns).prod() ** (periods_per_year / len(returns)) - 1.0
    return returns.mean() * periods_per_year


def annualized_volatility(
    returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int = 252,
) -> Union[float, pd.Series]:
    """Compute annualized sample return volatility."""
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(
    returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int = 252,
    rf: float = 0.0,
    compounded: bool = False,
) -> Union[float, pd.Series]:
    """Compute annualized Sharpe ratio."""
    return (annualized_return(returns, periods_per_year, compounded) - rf) / annualized_volatility(
        returns, periods_per_year
    )


def compound_returns(returns: Union[pd.Series, pd.DataFrame]) -> Union[float, pd.Series]:
    """Compute cumulative compounded return via log1p/expm1 numerical stability."""
    return np.expm1(np.log1p(returns).sum())


def downside_semideviation(
    returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int = 252,
    zero_mean: bool = False,
) -> pd.DataFrame:
    """Compute annualized downside semideviation below mean (or zero)."""
    df = returns.to_frame() if isinstance(returns, pd.Series) else returns
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas Series or DataFrame.")

    out = {}
    for col in df.columns:
        r = df[col].dropna()
        threshold = 0.0 if zero_mean else r.mean()
        downside = r[r < threshold] - threshold
        out[col] = [np.sqrt(np.mean(downside**2)) * np.sqrt(periods_per_year)]
    return pd.DataFrame(out, index=["Semideviation"])


def sortino_ratio(
    returns: Union[pd.Series, pd.DataFrame],
    periods_per_year: int = 252,
    rf: float = 0.0,
    compounded: bool = False,
) -> pd.DataFrame:
    """Compute annualized Sortino ratio using downside semideviation."""
    excess_ret = annualized_return(returns, periods_per_year, compounded) - rf
    semi = downside_semideviation(returns, periods_per_year)
    res = excess_ret / semi.loc["Semideviation"]
    return res.to_frame(name="Sortino").T if isinstance(res, pd.Series) else pd.DataFrame({"Sortino": [res]})


def compute_drawdowns(returns: pd.Series, initial_wealth: float = 1000.0) -> pd.DataFrame:
    """Compute wealth index, running high-water mark, and relative drawdown series."""
    wealth = initial_wealth * (1.0 + returns).cumprod()
    peaks = wealth.cummax()
    dd = (wealth - peaks) / peaks
    return pd.DataFrame({"Wealth": wealth, "Peaks": peaks, "Drawdowns": dd})


def kolmogorov_smirnov_normality(
    returns: Union[pd.Series, pd.DataFrame],
) -> List[st._stats_py.KstestResult]:
    """Run one-sample Kolmogorov-Smirnov test against fitted Gaussian distribution."""
    df = returns.to_frame() if isinstance(returns, pd.Series) else returns
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas Series or DataFrame.")
    return [
        st.kstest(df[col].dropna(), st.norm(df[col].mean(), df[col].std()).cdf)
        for col in df.columns
    ]


def value_at_risk(
    returns: Union[pd.Series, pd.DataFrame],
    alpha: float = 0.01,
    interpolation: str = "linear",
) -> pd.DataFrame:
    """
    Compute Value-at-Risk (positive loss convention) under three specifications:
    Historical empirical quantile, Gaussian parametric, and Cornish-Fisher
    fourth-order Gram-Charlier expansion adjusting for skewness and excess kurtosis.
    """
    df = returns.to_frame() if isinstance(returns, pd.Series) else returns
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas Series or DataFrame.")

    res = pd.DataFrame(index=["Historical", "Gaussian", "Cornish-Fisher"], columns=df.columns, dtype=float)
    z = st.norm.ppf(alpha)

    for col in df.columns:
        r = df[col].dropna()
        s = r.skew()
        k = r.kurtosis()  # excess kurtosis in pandas
        z_cf = (
            z
            + (z**2 - 1.0) * s / 6.0
            + (z**3 - 3.0 * z) * k / 24.0
            - (2.0 * z**3 - 5.0 * z) * (s**2) / 36.0
        )
        res.loc["Historical", col] = float(-r.quantile(alpha, interpolation=interpolation))
        res.loc["Gaussian", col] = float(-(r.mean() + z * r.std()))
        res.loc["Cornish-Fisher", col] = float(-(r.mean() + z_cf * r.std()))
    return res


def conditional_var_historic(
    returns: Union[pd.Series, pd.DataFrame],
    alpha: float = 0.01,
    interpolation: str = "linear",
) -> Union[float, pd.Series]:
    """Compute Historical Conditional VaR / Expected Shortfall (positive loss convention)."""
    if isinstance(returns, pd.Series):
        r = returns.dropna()
        cutoff = r.quantile(alpha, interpolation=interpolation)
        tail_losses = r[r <= cutoff]
        return float(-tail_losses.mean())
    if isinstance(returns, pd.DataFrame):
        return returns.apply(conditional_var_historic, alpha=alpha, interpolation=interpolation)
    raise TypeError("Expected returns to be a pandas Series or DataFrame.")


def portfolio_summary_stats(
    returns: pd.DataFrame,
    periods_per_year: int = 252,
    compounded: bool = False,
    rf: float = 0.03,
) -> pd.DataFrame:
    """Aggregate annualized return, volatility, higher moments, tail risk, and drawdown metrics."""
    return pd.DataFrame(
        {
            "Annualized Return": annualized_return(returns, periods_per_year, compounded),
            "Annualized Vol": annualized_volatility(returns, periods_per_year),
            "Skewness": returns.skew(),
            "Excess Kurtosis": returns.kurtosis(),
            "Cornish-Fisher VaR (5%)": value_at_risk(returns, alpha=0.05).loc["Cornish-Fisher"],
            "Historic CVaR (5%)": conditional_var_historic(returns, alpha=0.05),
            "Sharpe Ratio": sharpe_ratio(returns, periods_per_year, rf, compounded),
            "Max Drawdown": returns.apply(lambda col: compute_drawdowns(col).Drawdowns.min()),
        }
    )


# =============================================================================
# 2. COVARIANCE REGULARIZATION & EWMA FILTERING
# =============================================================================


def sample_covariance(returns: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """Sample covariance matrix estimator."""
    return returns.cov()


def constant_correlation_covariance(returns: pd.DataFrame, **kwargs: Any) -> pd.DataFrame:
    """Elton-Gruber Constant Correlation covariance matrix estimator."""
    corr_mat = returns.corr()
    n_assets = corr_mat.shape[0]
    rho_bar = (corr_mat.values.sum() - n_assets) / (n_assets * (n_assets - 1))
    const_corr = np.full_like(corr_mat.values, rho_bar, dtype=float)
    np.fill_diagonal(const_corr, 1.0)
    stds = returns.std().values
    cov = np.diag(stds) @ const_corr @ np.diag(stds)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns)


def shrinkage_covariance(
    returns: pd.DataFrame,
    prior: Callable[..., pd.DataFrame] = constant_correlation_covariance,
    delta: float = 0.5,
    **kwargs: Any,
) -> pd.DataFrame:
    """Linear shrinkage estimator blending structured prior and sample covariance."""
    return delta * prior(returns, **kwargs) + (1.0 - delta) * sample_covariance(returns, **kwargs)


def ewma_filter(series: Union[np.ndarray, pd.Series], alpha: float) -> np.ndarray:
    """Recursive Exponentially Weighted Moving Average filter (alpha = 1 - lambda)."""
    arr = np.asarray(series, dtype=float)
    out = np.zeros_like(arr)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


# =============================================================================
# 3. MEAN-VARIANCE, RISK PARITY, MDP & ENC-REGULARIZED OPTIMIZATION
# =============================================================================


def portfolio_return(
    weights: np.ndarray,
    returns: Optional[pd.DataFrame] = None,
    periods_per_year: int = 252,
    compounded: bool = False,
    er_assumed: Optional[Union[np.ndarray, pd.Series]] = None,
) -> float:
    """Compute annualized expected return of a weighted portfolio."""
    er = (
        annualized_return(returns, periods_per_year, compounded)
        if er_assumed is None
        else np.asarray(er_assumed, dtype=float)
    )
    return float(np.asarray(er) @ np.asarray(weights))


def portfolio_variance(
    weights: np.ndarray,
    returns: Optional[pd.DataFrame] = None,
    periods_per_year: int = 252,
    volatility: bool = False,
    cov_assumed: Optional[Union[np.ndarray, pd.DataFrame]] = None,
) -> float:
    """Compute annualized portfolio variance (or volatility if volatility=True)."""
    cov_mat = (
        returns.cov().values * periods_per_year
        if cov_assumed is None
        else np.asarray(cov_assumed, dtype=float)
    )
    w = np.asarray(weights, dtype=float)
    var = float(w @ cov_mat @ w)
    return float(np.sqrt(max(var, 0.0))) if volatility else var


def target_return_portfolio(
    returns: Optional[pd.DataFrame] = None,
    target_return: Optional[float] = None,
    bounds: Optional[Sequence[Tuple[float, float]]] = None,
    periods_per_year: int = 252,
    compounded: bool = False,
    er_assumed: Optional[Union[np.ndarray, pd.Series]] = None,
    cov_assumed: Optional[Union[np.ndarray, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """
    Solve quadratic program for Global Minimum Variance (target_return=None)
    or target-return efficient portfolio.
    """
    n_assets = len(returns.columns) if returns is not None else len(cov_assumed)
    w0 = np.full(n_assets, 1.0 / n_assets)
    opt_bounds = (
        None
        if bounds is None
        else [tuple(bounds)] * n_assets
        if (len(bounds) == 2 and not isinstance(bounds[0], (list, tuple)))
        else bounds
    )

    constraints: List[Dict[str, Any]] = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]
    if target_return is not None:
        constraints.append(
            {
                "type": "eq",
                "fun": lambda w: portfolio_return(
                    w, returns, periods_per_year, compounded, er_assumed
                )
                - float(target_return),
            }
        )

    res = sco.minimize(
        lambda w: portfolio_variance(w, returns, periods_per_year, False, cov_assumed),
        w0,
        method="SLSQP",
        bounds=opt_bounds,
        constraints=constraints,
    )
    er_out = (
        float(target_return)
        if target_return is not None
        else (
            portfolio_return(res.x, returns, periods_per_year, compounded, er_assumed)
            if (returns is not None or er_assumed is not None)
            else None
        )
    )
    return {"w": res.x, "er": er_out, "vol": float(np.sqrt(max(res.fun, 0.0)))}


def efficient_frontier(
    returns: Optional[pd.DataFrame] = None,
    return_range: Tuple[float, float] = (0.01, 0.40),
    n_points: int = 40,
    plot: Optional[str] = None,
    periods_per_year: int = 252,
    compounded: bool = False,
    er_assumed: Optional[Union[np.ndarray, pd.Series]] = None,
    cov_assumed: Optional[Union[np.ndarray, pd.DataFrame]] = None,
) -> Union[Dict[str, np.ndarray], go.Figure]:
    """Compute or visualize the Markowitz mean-variance frontier and GMVP."""
    mu_grid = np.linspace(return_range[0], return_range[1], n_points)
    sigma_grid = np.array(
        [
            target_return_portfolio(
                returns,
                float(mu),
                periods_per_year=periods_per_year,
                compounded=compounded,
                er_assumed=er_assumed,
                cov_assumed=cov_assumed,
            )["vol"]
            for mu in mu_grid
        ]
    )

    if plot is None:
        return {"sigma": sigma_grid, "er": mu_grid}

    gmvp = target_return_portfolio(
        returns,
        target_return=None,
        periods_per_year=periods_per_year,
        compounded=compounded,
        er_assumed=er_assumed,
        cov_assumed=cov_assumed,
    )
    fig = go.Figure()
    if plot == "curve":
        fig.add_trace(go.Scatter(x=sigma_grid, y=mu_grid, line=dict(color="Blue", width=3)))
    elif plot == "mvp":
        fig.add_trace(go.Scatter(x=sigma_grid, y=mu_grid, line=dict(color="Blue", width=3)))
        fig.add_trace(
            go.Scatter(
                x=[gmvp["vol"]],
                y=[gmvp["er"]],
                mode="markers",
                marker=dict(color="Red", line=dict(color="Black", width=2), size=10),
            )
        )
    elif plot == "full":
        fig.add_trace(
            go.Scatter(x=sigma_grid, y=mu_grid, line=dict(color="Blue", dash="dash"))
        )
        eff_mask = mu_grid >= gmvp["er"]
        fig.add_trace(
            go.Scatter(
                x=sigma_grid[eff_mask], y=mu_grid[eff_mask], line=dict(color="Blue", width=3)
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[gmvp["vol"]],
                y=[gmvp["er"]],
                mode="markers",
                marker=dict(color="Red", line=dict(color="Black", width=2), size=10),
            )
        )
    else:
        raise ValueError("Parameter 'plot' must be None, 'curve', 'mvp', or 'full'.")

    fig.update_layout(
        xaxis=dict(title_text="Volatility (σ)", zerolinecolor="Black"),
        yaxis=dict(title_text="Expected Return (μ)", zerolinecolor="Black"),
        showlegend=False,
        title=dict(text="Mean-Variance Efficient Frontier", x=0.5, font=dict(size=22, color="Navy")),
    )
    return fig


def max_sharpe_portfolio(
    returns: Optional[pd.DataFrame] = None,
    rf: Union[float, pd.Series] = 0.0,
    bounds: Tuple[float, float] = (0.0, 1.0),
    periods_per_year: int = 252,
    compounded: bool = False,
    er_assumed: Optional[Union[np.ndarray, pd.Series]] = None,
    cov_assumed: Optional[Union[np.ndarray, pd.DataFrame]] = None,
) -> Dict[str, Any]:
    """Compute tangency (maximum Sharpe ratio) portfolio weights via SLSQP."""
    n_assets = len(returns.columns) if returns is not None else len(cov_assumed)
    r_f = float(rf) if isinstance(rf, (int, float, np.floating)) else float(annualized_return(rf, periods_per_year))

    def _neg_sharpe(w: np.ndarray) -> float:
        er = portfolio_return(w, returns, periods_per_year, compounded, er_assumed)
        vol = portfolio_variance(w, returns, periods_per_year, True, cov_assumed)
        return -(er - r_f) / max(vol, 1e-12)

    res = sco.minimize(
        _neg_sharpe,
        np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=[bounds] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return {
        "w": res.x,
        "er": portfolio_return(res.x, returns, periods_per_year, compounded, er_assumed),
        "vol": portfolio_variance(res.x, returns, periods_per_year, True, cov_assumed),
        "sharpe": float(-res.fun),
    }


def weight_mvp_enc(
    returns: pd.DataFrame,
    min_enc: float,
    cov_estimator: Callable[..., pd.DataFrame] = sample_covariance,
    bounds: Optional[Tuple[float, float]] = (0.0, 1.0),
    **kwargs: Any,
) -> np.ndarray:
    """
    Minimum Variance Portfolio regularized by Effective Number of Constituents:
    ENC(w) = 1 / sum(w_i^2) >= min_enc (inverse Herfindahl concentration bound).
    """
    n_assets = len(returns.columns)
    if not (1.0 <= min_enc <= n_assets):
        raise ValueError(f"min_enc must lie in [1, {n_assets}].")

    cov_mat = cov_estimator(returns, **kwargs).values
    res = sco.minimize(
        lambda w: float(w @ cov_mat @ w),
        np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=None if bounds is None else [bounds] * n_assets,
        constraints=[
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "ineq", "fun": lambda w: (1.0 / np.sum(w**2)) - min_enc},
        ],
    )
    return res.x


def weight_maximum_diversification(
    returns: pd.DataFrame,
    cov_estimator: Callable[..., pd.DataFrame] = sample_covariance,
    bounds: Optional[Tuple[float, float]] = (0.0, 1.0),
    **kwargs: Any,
) -> np.ndarray:
    """Choueifaty-Coignard Maximum Diversification Portfolio (MDP) weights."""
    n_assets = len(returns.columns)
    cov_mat = cov_estimator(returns, **kwargs).values
    vols = np.sqrt(np.diag(cov_mat))

    def _neg_div_ratio(w: np.ndarray) -> float:
        port_vol = np.sqrt(max(float(w @ cov_mat @ w), 1e-16))
        return -float(w @ vols) / port_vol

    res = sco.minimize(
        _neg_div_ratio,
        np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=None if bounds is None else [bounds] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return res.x


def risk_contributions(returns: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    """Compute fractional marginal risk contributions RC_i = w_i (Sigma w)_i / (w^T Sigma w)."""
    cov_mat = returns.cov().values
    w = np.asarray(weights, dtype=float)
    total_var = float(w @ cov_mat @ w)
    return (cov_mat @ w) * w / total_var


def target_risk_contribution_weights(
    returns: pd.DataFrame,
    target_rc: np.ndarray,
) -> np.ndarray:
    """Solve for long-only portfolio weights matching target risk contributions."""
    n_assets = returns.shape[1]
    res = sco.minimize(
        lambda w: float(np.sum((risk_contributions(returns, w) - target_rc) ** 2)),
        np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return res.x


def equal_risk_contribution_weights(returns: pd.DataFrame) -> np.ndarray:
    """Compute Equal Risk Contribution (Risk Parity) portfolio weights."""
    n_assets = returns.shape[1]
    return target_risk_contribution_weights(returns, np.full(n_assets, 1.0 / n_assets))


# =============================================================================
# 4. BLACK-LITTERMAN BAYESIAN ALLOCATION
# =============================================================================


def implied_equilibrium_returns(
    risk_aversion: float,
    sigma: pd.DataFrame,
    market_weights: pd.Series,
) -> pd.Series:
    """Reverse-optimize CAPM equilibrium excess returns Pi = delta * Sigma * w_mkt."""
    pi = risk_aversion * sigma.dot(market_weights).squeeze()
    pi.name = "Implied Returns"
    return pi


def he_litterman_omega(sigma: pd.DataFrame, tau: float, p_pick: pd.DataFrame) -> pd.DataFrame:
    """Construct diagonal view-uncertainty matrix Omega proportional to prior covariance."""
    omega_full = p_pick.dot(tau * sigma).dot(p_pick.T)
    return pd.DataFrame(
        np.diag(np.diag(omega_full.values)), index=p_pick.index, columns=p_pick.index
    )


def black_litterman_posterior(
    w_prior: pd.Series,
    sigma_prior: pd.DataFrame,
    p_pick: pd.DataFrame,
    q_views: pd.Series,
    omega: Optional[pd.DataFrame] = None,
    risk_aversion: float = 2.5,
    tau: float = 0.02,
) -> Tuple[pd.Series, pd.DataFrame]:
    """Compute Black-Litterman posterior expected return vector and covariance matrix."""
    if omega is None:
        omega = he_litterman_omega(sigma_prior, tau, p_pick)

    pi = implied_equilibrium_returns(risk_aversion, sigma_prior, w_prior)
    tau_sigma = tau * sigma_prior

    middle_inv = la.inv(p_pick.dot(tau_sigma).dot(p_pick.T).values + omega.values)
    innovation = q_views.values - p_pick.dot(pi).values

    mu_bl = pi + pd.Series(
        tau_sigma.dot(p_pick.T).values @ middle_inv @ innovation, index=sigma_prior.index
    )
    sigma_bl = sigma_prior + pd.DataFrame(
        tau_sigma.values
        - tau_sigma.dot(p_pick.T).values @ middle_inv @ p_pick.dot(tau_sigma).values,
        index=sigma_prior.index,
        columns=sigma_prior.columns,
    )
    return mu_bl, sigma_bl


def analytical_tangency_weights(
    sigma: pd.DataFrame,
    mu: pd.Series,
    rf: float = 0.0,
) -> pd.Series:
    """Unconstrained analytical tangency portfolio weights Sigma^{-1}(mu - rf) / 1^T Sigma^{-1}(mu - rf)."""
    inv_sigma = pd.DataFrame(la.inv(sigma.values), index=sigma.columns, columns=sigma.index)
    raw_w = inv_sigma.dot(mu - rf)
    return raw_w / raw_w.sum()


# =============================================================================
# 5. ROLLING BACKTEST ENGINE, STYLE ANALYSIS & VISUALIZATION
# =============================================================================


def weight_equal(
    returns: pd.DataFrame,
    cap_weights: Optional[pd.DataFrame] = None,
    max_cw_mult: Optional[float] = None,
    microcap_threshold: Optional[float] = None,
    **kwargs: Any,
) -> pd.Series:
    """Equal-weighted (1/N) allocator with optional microcap filter and cap-weight tether."""
    n_assets = len(returns.columns)
    ew = pd.Series(1.0 / n_assets, index=returns.columns)
    if cap_weights is not None:
        cw = cap_weights.loc[returns.index[0]]
        if microcap_threshold is not None and microcap_threshold > 0:
            ew[cw < microcap_threshold] = 0.0
            ew = ew / ew.sum()
        if max_cw_mult is not None and max_cw_mult > 0:
            ew = np.minimum(ew, cw * max_cw_mult)
            ew = ew / ew.sum()
    return ew


def weight_cap(returns: pd.DataFrame, cap_weights: pd.DataFrame, **kwargs: Any) -> pd.Series:
    """Capitalization-weighted benchmark allocator."""
    return cap_weights.loc[returns.index[0]]


def weight_mvp(
    returns: pd.DataFrame,
    cov_estimator: Callable[..., pd.DataFrame] = sample_covariance,
    bounds: Optional[Tuple[float, float]] = (0.0, 1.0),
    **kwargs: Any,
) -> np.ndarray:
    """Minimum variance allocator wrapper for rolling backtests."""
    n_assets = len(returns.columns)
    cov_mat = cov_estimator(returns, **kwargs).values
    res = sco.minimize(
        lambda w: float(w @ cov_mat @ w),
        np.full(n_assets, 1.0 / n_assets),
        method="SLSQP",
        bounds=None if bounds is None else [bounds] * n_assets,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return res.x


def backtest_rolling_weights(
    returns: pd.DataFrame,
    window: int = 60,
    weighting: Callable[..., Union[np.ndarray, pd.Series]] = weight_equal,
    **kwargs: Any,
) -> pd.Series:
    """Run out-of-sample rolling estimation window backtest."""
    weights = pd.DataFrame(
        [weighting(returns.iloc[i : i + window], **kwargs) for i in range(len(returns) - window)],
        index=returns.iloc[window:].index,
        columns=returns.columns,
    )
    return (weights * returns.iloc[window:]).sum(axis="columns", min_count=1)


def tracking_error(
    weights: np.ndarray,
    target_returns: Union[np.ndarray, pd.Series],
    factor_returns: pd.DataFrame,
) -> float:
    """Compute root-sum-of-squares tracking error against factor building blocks."""
    residual = target_returns - (weights * factor_returns).sum(axis=1)
    return float(np.sqrt(np.sum(residual**2)))


def returns_based_style_analysis(
    dependent_returns: pd.Series,
    factor_returns: pd.DataFrame,
) -> pd.Series:
    """Sharpe (1992) constrained quadratic regression for style exposure decomposition."""
    n_factors = len(factor_returns.columns)
    res = sco.minimize(
        lambda w: tracking_error(w, dependent_returns, factor_returns),
        np.full(n_factors, 1.0 / n_factors),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_factors,
        constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
    )
    return pd.Series(res.x, index=factor_returns.columns)


def plot_return_distributions(
    returns: Union[pd.Series, pd.DataFrame],
    cdf: bool = False,
) -> go.Figure:
    """Plot empirical return histograms/CDFs overlaid with fitted Gaussian densities."""
    df = returns.to_frame() if isinstance(returns, pd.Series) else returns
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas Series or DataFrame.")

    n_cols = df.shape[1]
    if n_cols == 1:
        n_rows = 1
        fig = make_subplots(rows=1, cols=1)
    elif n_cols % 2 == 0:
        n_rows = n_cols // 2
        fig = make_subplots(rows=n_rows, cols=2, subplot_titles=df.columns, shared_yaxes=True)
    else:
        n_rows = (n_cols - 1) // 2 + 1
        specs = [[{}, {}]] * (n_rows - 1) + [[{"colspan": 2}, None]]
        fig = make_subplots(
            rows=n_rows, cols=2, subplot_titles=df.columns, shared_yaxes=True, specs=specs
        )

    row_map = [r for r in range(1, n_rows + 1) for _ in range(2)]
    for i in range(n_cols):
        r = df.iloc[:, i].dropna()
        row_idx = row_map[i]
        col_idx = 2 if (i + 1) % 2 == 0 else 1
        x_grid = (
            np.linspace(r.min(), r.max(), 100)
            if cdf
            else np.linspace(r.mean() - 3 * r.std(), r.mean() + 3 * r.std(), 100)
        )
        y_grid = (
            st.norm.cdf(x_grid, r.mean(), r.std())
            if cdf
            else st.norm.pdf(x_grid, r.mean(), r.std()) / 100.0
        )
        fig.add_trace(
            go.Histogram(
                x=r,
                marker=dict(color="Orange", line=dict(width=1.5, color="black")),
                histnorm="probability",
                cumulative=dict(enabled=cdf),
            ),
            row=row_idx,
            col=col_idx,
        )
        fig.add_trace(
            go.Scatter(x=x_grid, y=y_grid, line_color="DarkGreen", fill="tozeroy"),
            row=row_idx,
            col=col_idx,
        )

    fig.update_layout(
        title=dict(text="Empirical vs. Gaussian Return Distributions", font=dict(size=24), x=0.5),
        showlegend=False,
    )
    return fig


def fetch_sp500_tickers() -> List[str]:
    """Retrieve current S&P 500 constituent tickers from Wikipedia."""
    headers = {"User-Agent": "Mozilla/5.0"}
    resp = requests.get(
        "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15
    )
    resp.raise_for_status()
    soup = bs.BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"class": "wikitable"})
    tickers: List[str] = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all("td")
        if cells:
            ticker = cells[0].text.strip()
            if "." not in ticker:
                tickers.append(ticker)
    return tickers
