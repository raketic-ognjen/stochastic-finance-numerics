import numpy as np
import pandas as pd

from credal_risk_control import (
    build_empirical_regime_credal_transitions,
    calibrate_gamma_maximin_cppi_multiplier,
    credal_cppi_gap_bounds,
    hawkes_credit_spread_credal_envelope,
    imdp_value_iteration,
    imprecise_dirichlet_bounds,
    wilson_credal_interval,
)


def test_wilson_credal_interval_zero_events_non_degenerate():
    low, high = wilson_credal_interval(k_events=0, n_trials=252, confidence=0.95)
    assert low == 0.0
    assert 0.01 < high < 0.03


def test_imprecise_dirichlet_bounds_bracketing():
    low, high = imprecise_dirichlet_bounds([10, 90], prior_strength=2.0)
    assert np.all(low < high)
    assert np.sum(low) < 1.0 < np.sum(high)


def test_hawkes_credal_envelope_ordering():
    env = hawkes_credit_spread_credal_envelope(
        current_intensity=0.10,
        baseline_bounds=(0.015, 0.030),
        alpha_bounds=(0.45, 0.65),
        beta_bounds=(1.40, 1.70),
        tenor=3.0,
    )
    assert env["spread_lower"] < env["spread_midpoint"] < env["spread_upper"]
    assert env["epistemic_width"] > 0.0


def test_gamma_maximin_cppi_multiplier_is_more_conservative_than_naive():
    cal = calibrate_gamma_maximin_cppi_multiplier(
        max_tolerable_gap_prob=0.05,
        jump_intensity_bounds=(0.3, 1.2),
        jump_mean_bounds=(-0.32, -0.15),
        jump_vol_bounds=(0.06, 0.14),
        horizon_years=1.0,
    )
    assert cal["robust_multiplier_gamma_maximin"] < cal["naive_multiplier_midpoint"]
    assert cal["robust_upper_breach_prob"] <= 0.05 + 1e-12


def test_imdp_value_iteration_shifts_to_defensive_action_under_high_ambiguity():
    rewards = np.array([
        [0.10, 0.04],
        [-0.25, 0.02],
    ])
    p_low_tight = np.array([
        [[0.92, 0.02], [0.92, 0.02]],
        [[0.25, 0.65], [0.25, 0.65]],
    ])
    p_high_tight = np.array([
        [[0.98, 0.08], [0.98, 0.08]],
        [[0.35, 0.75], [0.35, 0.75]],
    ])
    res_tight = imdp_value_iteration(rewards, p_low_tight, p_high_tight, gamma=0.95)
    assert res_tight["policy"][0] == 0

    p_low_amb = np.array([
        [[0.55, 0.05], [0.55, 0.05]],
        [[0.10, 0.70], [0.10, 0.70]],
    ])
    p_high_amb = np.array([
        [[0.95, 0.45], [0.95, 0.45]],
        [[0.30, 0.90], [0.30, 0.90]],
    ])
    res_amb = imdp_value_iteration(rewards, p_low_amb, p_high_amb, gamma=0.95)
    assert res_amb["value"][0] < res_tight["value"][0]
    assert res_amb["policy"][1] == 1


def test_empirical_regime_credal_transitions_valid_bounds():
    rng = np.random.default_rng(42)
    ret = pd.Series(rng.normal(0.0004, 0.012, size=500))
    out = build_empirical_regime_credal_transitions(ret, vol_window=20, ambiguity_radius=0.05)
    assert np.all(out["p_lower"] <= out["p_empirical"])
    assert np.all(out["p_empirical"] <= out["p_upper"])
    assert np.all(out["p_lower"].sum(axis=1) <= 1.0 + 1e-12)
    assert np.all(out["p_upper"].sum(axis=1) >= 1.0 - 1e-12)


if __name__ == "__main__":
    for fn in [
        test_wilson_credal_interval_zero_events_non_degenerate,
        test_imprecise_dirichlet_bounds_bracketing,
        test_hawkes_credal_envelope_ordering,
        test_gamma_maximin_cppi_multiplier_is_more_conservative_than_naive,
        test_imdp_value_iteration_shifts_to_defensive_action_under_high_ambiguity,
        test_empirical_regime_credal_transitions_valid_bounds,
    ]:
        fn()
        print(f"PASS: {fn.__name__}")
