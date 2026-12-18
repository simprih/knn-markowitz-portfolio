"""Step 2 - Walk-forward backtest engine and Markowitz optimizer (module 2, Pierre).

Every strategy is a function `weights_fn(past) -> w`:
  * `past` is what is known at the signal date of week t (the session before
    the rebalance close): see `known_past`;
  * `w` is the vector of weights bought at the rebalance close of week t and
    held until `target_end_date`.

Markowitz strategies are built from an estimator `estimate(past) -> (mu, Sigma)`
with `markowitz_strategy`, so the baseline and the k-NN only differ by their
estimator (same optimizer, same cap, same costs).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import config as C


# ------------------------------------------------------------ information --
def known_past(df, t):
    """Rows up to week t, with every return not yet known at the signal date hidden.

    The signal of week t is computed at `signal_date` (the session before the
    rebalance close), so:
      * ret_<asset> of a row is known only if its `rebalance_date` <= signal date
        (this hides the return of the current week, which ends at the rebalance close);
      * ret_next_<asset> of a row is known only if its `target_end_date` <= signal date.
    The features and the risk-free rate of row t are computed at the signal date,
    so they stay visible.
    """
    cutoff = df.at[t, "signal_date"]
    past = df.loc[:t].copy()
    past.loc[past["rebalance_date"] > cutoff, C.RETURNS] = np.nan
    past.loc[~(past["target_end_date"] <= cutoff), C.TARGETS] = np.nan
    return past


def holding_weeks(df, start, end):
    """Labelled weeks whose rebalance date is in [start, end], checked to be consecutive."""
    weeks = df.loc[df["rebalance_date"].between(start, end) & df["has_target"]]
    if not np.array_equal(weeks["target_end_date"].iloc[:-1].to_numpy(),
                          weeks["rebalance_date"].iloc[1:].to_numpy()):
        raise ValueError("The backtest needs consecutive holding periods.")
    return weeks


# --------------------------------------------------------------- optimizer --
def max_sharpe_weights(mu, Sigma, rf, w_max):
    """Long-only, fully invested portfolio with the highest Sharpe ratio.

    max  w'(mu - rf) / sqrt(w' Sigma w)   s.t.  sum(w) = 1,  0 <= w_i <= w_max

    If no feasible portfolio has a positive expected excess return, maximizing
    a negative Sharpe ratio would favour the most volatile portfolio, so we
    fall back to the minimum-variance one (AI_AUDIT #7).
    """
    excess = np.asarray(mu) - rf
    n = len(excess)
    # best expected excess return under the cap: fill the best assets up to w_max
    best_case = np.clip(1 - w_max * np.arange(n), 0, w_max) @ np.sort(excess)[::-1]
    if best_case <= 0:
        return min_variance_weights(Sigma, w_max)

    def neg_sharpe(w):
        return -(w @ excess) / np.sqrt(w @ Sigma @ w)

    return _solve(neg_sharpe, n, w_max)


def min_variance_weights(Sigma, w_max):
    """Long-only, fully invested portfolio with the lowest variance.

    Weekly variances are tiny (~1e-4), below the optimizer's default stopping
    tolerance, so Sigma is rescaled by its average variance first. This does
    not change the solution, only the units.
    """
    S = Sigma / np.mean(np.diag(Sigma))
    return _solve(lambda w: w @ S @ w, len(Sigma), w_max)


def _solve(objective, n, w_max):
    if not 1 / n <= w_max <= 1:
        raise ValueError("The cap must allow a fully invested portfolio.")
    w0 = np.full(n, 1 / n)                        # start from equal weights
    res = minimize(objective, w0, method="SLSQP",
                   bounds=[(0, w_max)] * n,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1}],
                   options={"ftol": 1e-12, "maxiter": 500})
    if not res.success:
        raise RuntimeError(f"Markowitz solver failed: {res.message}")
    w = np.clip(res.x, 0, w_max)
    return w / w.sum()


def markowitz_strategy(estimate, w_max=C.WEIGHT_CAP, min_variance=False):
    """Turn an estimator `estimate(past) -> (mu, Sigma)` into a strategy."""
    def weights_fn(past):
        mu, Sigma = estimate(past)
        if min_variance:
            return min_variance_weights(Sigma, w_max)
        rf = past["rf_weekly"].iloc[-1]          # 13-week yield at the signal date of t
        return max_sharpe_weights(mu, Sigma, rf, w_max)
    return weights_fn


# ------------------------------------------------------------- walk-forward --
def walk_forward(df, weights_fn, start, end, cost_bps=C.COST_BPS):
    """Weekly walk-forward backtest on the holding weeks between `start` and `end`.

    For each week t: weights are decided with `known_past(df, t)`, bought at the
    rebalance close of t and held until `target_end_date`. Costs: `cost_bps` per
    unit of one-way turnover, measured from the weights after their drift during
    the previous week; the first purchase from cash is a turnover of 1.

    Returns one row per holding week (indexed by its end date): gross and net
    return, turnover, cost, risk-free rate, net wealth and the weights.
    """
    weeks = holding_weeks(df, start, end)
    rows = []
    w_prev = None
    for t in weeks.index:
        w = np.asarray(weights_fn(known_past(df, t)), dtype=float)
        if abs(w.sum() - 1) > 1e-7 or w.min() < -1e-7:
            raise ValueError("Portfolio weights must be long only and sum to one.")

        r_next = df.loc[t, C.TARGETS].to_numpy(dtype=float)
        turnover = 1.0 if w_prev is None else 0.5 * np.abs(w - w_prev).sum()
        cost = turnover * cost_bps / 1e4
        gross = w @ r_next
        net = (1 - cost) * (1 + gross) - 1       # costs paid at the rebalance
        rows.append({"target_end_date": df.at[t, "target_end_date"],
                     "gross": gross, "net": net, "turnover": turnover, "cost": cost,
                     "rf": df.at[t, "rf_weekly"], **dict(zip(C.ASSETS, w))})
        # weights drift with returns during the week, before the next rebalance
        w_prev = w * (1 + r_next) / (1 + gross)
    res = pd.DataFrame(rows).set_index("target_end_date")
    res.insert(5, "wealth", (1 + res["net"]).cumprod())
    return res


def walk_forward_forecasts(df, estimate, start, end):
    """Forecasts of an estimator, week by week, for the ML-level metrics.

    Returns (mu_hat, Sigma_hat): a DataFrame of the 6 mean forecasts indexed like
    the holding weeks, and an array of covariance forecasts (weeks x 6 x 6).
    """
    weeks = holding_weeks(df, start, end)
    mus, Sigmas = [], []
    for t in weeks.index:
        mu, Sigma = estimate(known_past(df, t))
        mus.append(mu)
        Sigmas.append(Sigma)
    return pd.DataFrame(mus, index=weeks.index, columns=C.ASSETS), np.array(Sigmas)
