"""Step 2 - Evaluation metrics (module 2, Pierre).

Portfolio metrics on the output of `backtest.walk_forward`, a paired block
bootstrap for Sharpe differences, and forecast metrics for mu_hat.
"""
import numpy as np
import pandas as pd

from src import config as C

WEEKS_PER_YEAR = 52


def sharpe(excess, axis=0):
    """Annualized Sharpe ratio of weekly excess returns."""
    return np.sqrt(WEEKS_PER_YEAR) * np.mean(excess, axis=axis) / np.std(excess, axis=axis, ddof=1)


def portfolio_metrics(res):
    """Compounded annual return, volatility, net and gross Sharpe, max drawdown, turnover."""
    net = res["net"].to_numpy()
    rf = res["rf"].to_numpy()
    wealth = np.r_[1.0, res["wealth"].to_numpy()]
    drawdown = wealth / np.maximum.accumulate(wealth) - 1
    return {
        "annual_return": wealth[-1] ** (WEEKS_PER_YEAR / len(net)) - 1,
        "annual_volatility": net.std(ddof=1) * np.sqrt(WEEKS_PER_YEAR),
        "net_sharpe": sharpe(net - rf),
        "gross_sharpe": sharpe(res["gross"].to_numpy() - rf),
        "max_drawdown": -drawdown.min(),
        "mean_turnover": res["turnover"].mean(),   # includes the initial purchase
    }


def paired_sharpe_interval(left, right, repetitions=2000, block_weeks=8, stationary=False):
    """95% interval of Sharpe(left) - Sharpe(right) by a paired block bootstrap.

    Blocks of consecutive weeks keep the short-term dependence of returns, and
    the same blocks are drawn for both strategies (paired comparison).
    Default: fixed blocks of `block_weeks`. With `stationary=True`: stationary
    bootstrap (Politis and Romano, 1994), block lengths drawn at random with a
    mean of `block_weeks`, as planned in Week 1.
    """
    rng = np.random.default_rng(C.SEED)
    a = (left["net"] - left["rf"]).to_numpy()
    b = (right["net"] - right["rf"]).to_numpy()
    n_weeks = len(a)
    if stationary:
        # a new block starts with probability 1/block_weeks, otherwise the next week follows
        new_block = rng.random((repetitions, n_weeks)) < 1 / block_weeks
        new_block[:, 0] = True
        starts = rng.integers(0, n_weeks, size=(repetitions, n_weeks))
        t = np.arange(n_weeks)
        last_start = np.maximum.accumulate(np.where(new_block, t, 0), axis=1)
        indices = (np.take_along_axis(starts, last_start, axis=1) + t - last_start) % n_weeks
    else:
        starts = rng.integers(0, n_weeks - block_weeks + 1,
                              size=(repetitions, int(np.ceil(n_weeks / block_weeks))))
        indices = (starts[:, :, None] + np.arange(block_weeks)).reshape(repetitions, -1)[:, :n_weeks]
    differences = sharpe(a[indices], axis=1) - sharpe(b[indices], axis=1)
    return np.quantile(differences, [0.025, 0.975])


def reality_check(candidates, benchmark, repetitions=2000, block_weeks=8):
    """White's (2000) Reality Check for the best of several strategies.

    We pick the best of `candidates` on the same weeks, so its gain against
    `benchmark` is biased upwards. On the same block bootstrap as above, we
    centre each candidate's Sharpe difference on its observed value (no skill)
    and look at the best of them: the p-value is the share of resamples where
    this best beats the observed best gain. We also re-select the winner in
    each resample to get a selection-aware 95% interval of the best gain.
    """
    rng = np.random.default_rng(C.SEED)
    A = np.array([(c["net"] - c["rf"]).to_numpy() for c in candidates])
    b = (benchmark["net"] - benchmark["rf"]).to_numpy()
    n_weeks = len(b)
    starts = rng.integers(0, n_weeks - block_weeks + 1,
                          size=(repetitions, int(np.ceil(n_weeks / block_weeks))))
    indices = (starts[:, :, None] + np.arange(block_weeks)).reshape(repetitions, -1)[:, :n_weeks]
    observed = sharpe(A, axis=1) - sharpe(b)
    resampled = np.stack([sharpe(a[indices], axis=1) - sharpe(b[indices], axis=1) for a in A], axis=1)
    best_without_skill = (resampled - observed).max(axis=1)
    return {
        "best_gain": float(observed.max()),
        "p_value": float(np.mean(best_without_skill >= observed.max())),
        "best_without_skill_95q": float(np.quantile(best_without_skill, 0.95)),
        "selection_aware_95ci": np.quantile(resampled.max(axis=1), [0.025, 0.975]).tolist(),
    }


def return_accuracy(actual, mu_hat, benchmark_mu):
    """MSE and out-of-sample R2 of mu_hat per ETF, against a benchmark forecast.

    R2_oos = 1 - MSE(model) / MSE(benchmark), with the historical mean as the
    benchmark (Campbell and Thompson, 2008): R2 > 0 means better than the plain
    average of everything observed so far.
    """
    mse = (actual - mu_hat).pow(2).mean()
    benchmark_mse = (actual - benchmark_mu).pow(2).mean()
    return pd.DataFrame({
        "rolling_mse": mse,
        "historical_mse": benchmark_mse,
        "rolling_rmse_pct": 100 * np.sqrt(mse),
        "oos_r2": 1 - mse / benchmark_mse,
    })
