"""Step 2 - Baseline estimators and benchmark (module 2, Pierre).

* Rolling-window Markowitz (the baseline): mu and Sigma estimated on the last
  `window` completed weekly returns, Sigma shrunk with Ledoit-Wolf, then the
  same optimizer as every other model (`backtest.markowitz_strategy`).
* Historical mean: all returns known so far (benchmark of the out-of-sample R2).
* Equal weight 1/N (benchmark, no estimation).

Estimators only read the ret_<asset> columns of `past`. `backtest.known_past`
has already hidden the returns not known at the signal date, so dropping the
missing rows leaves the completed weeks only.
"""
import numpy as np
from sklearn.covariance import LedoitWolf

from src import config as C


def rolling_estimate(window=52):
    """Estimator using the last `window` weekly returns known at the signal date."""
    def estimate(past):
        R = past[C.RETURNS].dropna().tail(window).to_numpy()
        if len(R) < window:
            raise ValueError(f"Only {len(R)} known weeks, {window} needed.")
        return R.mean(axis=0), LedoitWolf().fit(R).covariance_
    return estimate


def expanding_mean_estimate(past):
    """Historical mean of all returns known at the signal date (expanding window).

    This is the benchmark forecast of Campbell and Thompson (2008) for the
    out-of-sample R2: a model is useful only if it beats the plain average of
    everything observed so far.
    """
    R = past[C.RETURNS].dropna().to_numpy()
    return R.mean(axis=0), LedoitWolf().fit(R).covariance_


def equal_weight(past):
    """1/N: the same weight in each ETF, rebalanced every week."""
    return np.full(len(C.ASSETS), 1 / len(C.ASSETS))
