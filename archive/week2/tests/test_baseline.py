"""Checks on the information cutoff, the optimizer and the cost calculation."""
import numpy as np
import pandas as pd
import pytest

from src import config as C
from src.backtest import (known_past, markowitz_strategy, max_sharpe_weights,
                          min_variance_weights, walk_forward)
from src.baseline import equal_weight, rolling_estimate
from src.data import build_dataset


def test_execution_close_and_future_cannot_change_forecast():
    df, _ = build_dataset()
    t = pd.Timestamp("2014-06-06")
    mu, Sigma = rolling_estimate(52)(known_past(df, t))
    # only weeks completed by the signal date (the session before the rebalance)
    known = df.loc[df["rebalance_date"] <= df.at[t, "signal_date"], C.RETURNS].tail(52)
    np.testing.assert_allclose(mu, known.mean())
    # the current week's return and all later returns cannot move the forecast
    changed = df.copy()
    changed.loc[changed.index >= t, C.RETURNS + C.TARGETS] = 100.0
    check_mu, check_Sigma = rolling_estimate(52)(known_past(changed, t))
    np.testing.assert_array_equal(mu, check_mu)
    np.testing.assert_array_equal(Sigma, check_Sigma)


def test_known_past_hides_unfinished_targets():
    df, _ = build_dataset()
    t = pd.Timestamp("2014-06-06")
    past = known_past(df, t)
    cutoff = df.at[t, "signal_date"]
    visible = past[C.TARGETS].notna().all(axis=1)
    assert (past.loc[visible, "target_end_date"] <= cutoff).all()
    assert past.loc[t, C.RETURNS].isna().all()            # ends at the rebalance close
    assert past.loc[t, C.FEATURES].notna().all()          # computed at the signal date


def test_optimizer_on_symmetric_portfolio_and_negative_premia():
    n = len(C.ASSETS)
    Sigma = np.eye(n) * 0.0004
    equal = np.full(n, 1 / n)
    mu = np.full(n, 0.01)
    np.testing.assert_allclose(min_variance_weights(Sigma, 0.40), equal, atol=1e-7)
    np.testing.assert_allclose(max_sharpe_weights(mu, Sigma, 0.0001, 0.40), equal, atol=1e-7)
    # no portfolio is expected to beat the risk-free rate: minimum variance, not the riskiest corner
    np.testing.assert_allclose(max_sharpe_weights(-mu, Sigma, 0.0001, 0.40), equal, atol=1e-7)


def test_optimizers_beat_a_random_search():
    rng = np.random.default_rng(C.SEED)
    A = rng.normal(size=(6, 6))
    Sigma = (A @ A.T + 6 * np.eye(6)) * 1e-5
    mu = rng.normal(0.002, 0.002, size=6)
    w_max, rf = 0.40, 0.0001
    W = rng.dirichlet(np.ones(6), size=20_000)
    W = W[(W <= w_max).all(axis=1)]                      # feasible random portfolios
    w_mv = min_variance_weights(Sigma, w_max)
    assert w_mv @ Sigma @ w_mv <= np.einsum("ij,jk,ik->i", W, Sigma, W).min() + 1e-12
    w_ms = max_sharpe_weights(mu, Sigma, rf, w_max)
    sharpe_random = (W @ mu - rf) / np.sqrt(np.einsum("ij,jk,ik->i", W, Sigma, W))
    assert (w_ms @ mu - rf) / np.sqrt(w_ms @ Sigma @ w_ms) >= sharpe_random.max() - 1e-9
    for w in (w_mv, w_ms):
        assert abs(w.sum() - 1) < 1e-9 and w.min() >= 0 and w.max() <= w_max + 1e-9


def _toy_weeks(returns):
    dates = pd.to_datetime(["2010-01-08", "2010-01-15", "2010-01-22"])
    df = pd.DataFrame(returns, columns=C.TARGETS, index=dates[:-1])
    df["rebalance_date"], df["target_end_date"] = dates[:-1], dates[1:]
    df["signal_date"] = df["rebalance_date"] - pd.Timedelta(days=1)
    df[C.RETURNS] = 0.0
    df["rf_weekly"], df["has_target"] = 0.0, True
    return df


def test_costs_use_drifted_weights_and_include_first_trade():
    returns = np.zeros((2, len(C.ASSETS)))
    returns[0, 0] = 0.2  # a 20% gain causes drift with otherwise unchanged target weights
    res = walk_forward(_toy_weeks(returns), equal_weight, "2010-01-01", "2010-12-31")
    expected_turnover = (1.2 / 6) / (1 + 0.2 / 6) - 1 / 6
    np.testing.assert_allclose(res["turnover"], [1, expected_turnover])
    assert abs(res["net"].iloc[0] - (0.999 * (1 + 0.2 / 6) - 1)) < 1e-12


def test_backtest_rejects_nonconsecutive_holding_periods():
    df, _ = build_dataset()
    validation = df.loc[df["split"].eq("validation") & df["has_target"]]
    gap = df.drop(validation.index[1])
    with pytest.raises(ValueError, match="consecutive"):
        walk_forward(gap, equal_weight, C.VALID_START, C.VALID_END)


def test_strategy_weights_are_capped_and_fully_invested():
    df, _ = build_dataset()
    strategy = markowitz_strategy(rolling_estimate(52), C.WEIGHT_CAP)
    res = walk_forward(df, strategy, "2012-01-01", "2012-06-30")
    w = res[C.ASSETS].to_numpy()
    np.testing.assert_allclose(w.sum(axis=1), 1)
    assert w.min() >= 0 and w.max() <= C.WEIGHT_CAP + 1e-9


def test_zero_cost_leaves_gross_return_unchanged():
    returns = np.full((2, len(C.ASSETS)), 0.01)
    res = walk_forward(_toy_weeks(returns), equal_weight, "2010-01-01", "2010-12-31", cost_bps=0)
    np.testing.assert_allclose(res["net"], res["gross"])
    np.testing.assert_allclose(res["cost"], 0)


def test_reality_check_finds_no_skill_when_candidates_copy_the_benchmark():
    """Candidates identical to the benchmark: no gain, and no evidence of skill."""
    import numpy as np
    import pandas as pd
    from src.metrics import reality_check

    rng = np.random.default_rng(0)
    bench = pd.DataFrame({"net": rng.normal(0.002, 0.01, 364), "rf": 0.0})
    result = reality_check([bench.copy(), bench.copy()], bench, repetitions=200)
    assert abs(result["best_gain"]) < 1e-12
    assert result["p_value"] > 0.5


def test_stationary_bootstrap_gives_an_ordered_interval_around_the_gain():
    """The stationary option (random block lengths) must bracket the observed gap."""
    import numpy as np
    import pandas as pd
    from src.metrics import paired_sharpe_interval, sharpe

    rng = np.random.default_rng(1)
    left = pd.DataFrame({"net": rng.normal(0.003, 0.01, 364), "rf": 0.0})
    right = pd.DataFrame({"net": rng.normal(0.001, 0.01, 364), "rf": 0.0})
    low, high = paired_sharpe_interval(left, right, repetitions=500, stationary=True)
    gap = sharpe(left["net"].to_numpy()) - sharpe(right["net"].to_numpy())
    assert low < gap < high
