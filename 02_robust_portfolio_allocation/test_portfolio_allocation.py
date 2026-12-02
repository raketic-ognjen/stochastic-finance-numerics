import numpy as np
import pandas as pd
import pytest

from portfolio_allocation import (
    analytical_tangency_weights,
    backtest_rolling_weights,
    black_litterman_posterior,
    conditional_var_historic,
    constant_correlation_covariance,
    equal_risk_contribution_weights,
    max_sharpe_portfolio,
    risk_contributions,
    shrinkage_covariance,
    value_at_risk,
    weight_maximum_diversification,
    weight_mvp,
    weight_mvp_enc,
)


@pytest.fixture
def synthetic_returns() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n_obs = 500
    cov = np.array(
        [
            [0.04, 0.015, 0.005, 0.010],
            [0.015, 0.09, 0.010, 0.020],
            [0.005, 0.010, 0.0225, 0.004],
            [0.010, 0.020, 0.004, 0.0625],
        ]
    ) / 252.0
    means = np.array([0.08, 0.12, 0.05, 0.10]) / 252.0
    data = rng.multivariate_normal(means, cov, size=n_obs)
    return pd.DataFrame(data, columns=["Asset_A", "Asset_B", "Asset_C", "Asset_D"])


def test_equal_risk_contribution_parity(synthetic_returns: pd.DataFrame):
    """Verify Risk Parity equalizes fractional risk contributions across all assets."""
    w_erc = equal_risk_contribution_weights(synthetic_returns)
    rc = risk_contributions(synthetic_returns, w_erc)
    assert np.isclose(np.sum(w_erc), 1.0)
    assert np.allclose(rc, np.full(4, 0.25), atol=1e-4)


def test_enc_concentration_constraint(synthetic_returns: pd.DataFrame):
    """Verify ENC-regularized MVP enforces 1 / sum(w_i^2) >= min_enc."""
    target_enc = 3.2
    w_enc = weight_mvp_enc(synthetic_returns, min_enc=target_enc)
    realized_enc = 1.0 / np.sum(w_enc**2)
    assert np.isclose(np.sum(w_enc), 1.0)
    assert realized_enc >= target_enc - 1e-4


def test_cornish_fisher_tail_risk_sensitivity():
    """Negatively skewed fat-tailed returns must yield higher Cornish-Fisher VaR than Gaussian VaR."""
    rng = np.random.default_rng(123)
    normal_part = rng.normal(0.0005, 0.01, size=2000)
    crash_shocks = rng.normal(-0.08, 0.02, size=40)
    skewed_series = pd.Series(np.concatenate([normal_part, crash_shocks]), name="SkewedAsset")

    var_df = value_at_risk(skewed_series, alpha=0.01)
    cvar = conditional_var_historic(skewed_series, alpha=0.01)

    assert var_df.loc["Cornish-Fisher", "SkewedAsset"] > var_df.loc["Gaussian", "SkewedAsset"]
    assert cvar >= var_df.loc["Historical", "SkewedAsset"]


def test_black_litterman_posterior_shift(synthetic_returns: pd.DataFrame):
    """Verify positive relative view increases posterior expected return and optimal weight."""
    sigma = synthetic_returns.cov() * 252.0
    w_mkt = pd.Series([0.25, 0.25, 0.25, 0.25], index=synthetic_returns.columns)

    # View: Asset_B outperforms Asset_C by 6% annualized
    p_pick = pd.DataFrame([[0.0, 1.0, -1.0, 0.0]], columns=synthetic_returns.columns)
    q_views = pd.Series([0.06])

    mu_bl, sigma_bl = black_litterman_posterior(w_mkt, sigma, p_pick, q_views)
    w_post = analytical_tangency_weights(sigma_bl, mu_bl)

    assert mu_bl["Asset_B"] - mu_bl["Asset_C"] > 0.03
    assert w_post["Asset_B"] > w_mkt["Asset_B"]


def test_shrinkage_and_rolling_backtest(synthetic_returns: pd.DataFrame):
    """Verify shrinkage covariance PSD property and out-of-sample rolling backtest execution."""
    cov_shrunk = shrinkage_covariance(synthetic_returns, prior=constant_correlation_covariance, delta=0.5)
    eigvals = np.linalg.eigvalsh(cov_shrunk.values)
    assert np.all(eigvals > 0)

    oos_ret = backtest_rolling_weights(
        synthetic_returns, window=100, weighting=weight_mvp, cov_estimator=shrinkage_covariance
    )
    assert len(oos_ret) == len(synthetic_returns) - 100
    assert not oos_ret.isna().any()

    mdp_w = weight_maximum_diversification(synthetic_returns)
    assert np.isclose(np.sum(mdp_w), 1.0)

    msr = max_sharpe_portfolio(synthetic_returns, bounds=(0.0, 1.0))
    assert np.isclose(np.sum(msr["w"]), 1.0)
