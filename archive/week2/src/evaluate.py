"""Calibrate and score the Week 2 baseline on the fixed validation period.

Every strategy runs through the same engine (`backtest.walk_forward`): only the
estimator `estimate(past) -> (mu, Sigma)` and the optimizer mode change.
"""
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from src import config as C
from src.backtest import holding_weeks, markowitz_strategy, walk_forward, walk_forward_forecasts
from src.baseline import equal_weight, expanding_mean_estimate, rolling_estimate
from src.data import download_prices, load_weekly, trading_sessions
from src.metrics import paired_sharpe_interval, portfolio_metrics, reality_check, return_accuracy
from src.style import ASSET_COLORS, METHOD_COLORS, apply_style

apply_style()

def variance_check(evaluation, weights, rolling_cov, historical_cov, daily):
    """Compare two variance forecasts for the same ex ante portfolio each week."""
    sessions = trading_sessions(evaluation["rebalance_date"].iloc[0], evaluation["target_end_date"].iloc[-1])
    prices = daily[C.ASSETS].reindex(sessions)
    if prices.isna().any().any():
        raise ValueError("An ETF close is missing inside the validation period.")
    rows = []
    for i, row in enumerate(evaluation.itertuples()):
        w = weights[i]
        holding_prices = prices.loc[row.rebalance_date:row.target_end_date]
        if (holding_prices.empty or holding_prices.index[0] != row.rebalance_date
                or holding_prices.index[-1] != row.target_end_date):
            raise ValueError("Missing daily prices at a holding-period boundary.")
        daily_wealth = (holding_prices / holding_prices.iloc[0]) @ w
        realized = daily_wealth.pct_change(fill_method=None).pow(2).sum()
        rows.append((realized, w @ rolling_cov[i] @ w, w @ historical_cov[i] @ w))
    return pd.DataFrame(rows, index=evaluation["target_end_date"],
                        columns=["realized_variance", "rolling_52_variance", "historical_variance"])


def plot_wealth(curves, initial_date):
    """Growth of $1 after costs, one colour per method (src/style.py), Sharpe in the legend."""
    fig, ax = plt.subplots(figsize=(7.2, 2.45), layout="constrained")
    for name, path, color in curves:
        wealth = pd.concat([pd.Series([1.0], index=[initial_date]), path["wealth"]])
        sharpe = portfolio_metrics(path)["net_sharpe"]
        ax.plot(wealth.index, wealth, color=color, linewidth=1.4, label=f"{name} (Sharpe {sharpe:.2f})")
    ax.set_ylabel("Growth of $1 after costs")
    ax.set_xlabel("Year")
    ax.legend(loc="upper left")
    fig.savefig(C.FIG_DIR / "week2_validation_wealth.png")
    plt.close(fig)


def plot_weights(path, label):
    """Weights held by one rule each week, stacked, one colour per ETF."""
    fig, ax = plt.subplots(figsize=(7.2, 2.2), layout="constrained")
    ax.stackplot(path.index, [100 * path[a] for a in C.ASSETS],
                 colors=[ASSET_COLORS[a] for a in C.ASSETS], labels=C.ASSETS, linewidth=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Weights (%)")
    ax.set_xlabel("Year")
    ax.grid(False)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.savefig(C.FIG_DIR / "week2_selected_weights.png")
    plt.close(fig)


def robustness(df, paths, equal):
    """Net Sharpe of every grid rule under other costs, a 30% cap and two sub-periods.

    Only the reported scenario (10 bps, 40% cap, 2010-2016) selects the rule. The
    other rows check that the ranking does not depend on one setting; they are
    not used to choose anything.
    """
    rules = list(paths) + ["equal"]
    columns = [f"{w}w {m}" for w, m in paths] + ["equal weight"]

    def run(cost_bps=C.COST_BPS, cap=C.WEIGHT_CAP):
        out = [walk_forward(df, markowitz_strategy(rolling_estimate(w), cap, min_variance=(m == "min_variance")),
                            C.VALID_START, C.VALID_END, cost_bps=cost_bps) for w, m in paths]
        return out + [walk_forward(df, equal_weight, C.VALID_START, C.VALID_END, cost_bps=cost_bps)]

    rows = {}
    for cost in (0, 5, 20):
        rows[f"costs {cost} bps"] = run(cost_bps=cost)
    rows["cap 30%"] = run(cap=0.30)
    reported = [paths[k] for k in paths] + [equal]
    rows["reported (10 bps, cap 40%)"] = reported
    for name, (a, b) in {"sub-period 2010-2013": ("2010", "2013"),
                         "sub-period 2014-2016": ("2014", "2016")}.items():
        rows[name] = [r.loc[a:b].assign(wealth=lambda d: (1 + d["net"]).cumprod()) for r in reported]
    table = pd.DataFrame({name: [portfolio_metrics(r)["net_sharpe"] for r in res]
                          for name, res in rows.items()}, index=columns).T
    table["best rule"] = table.drop(columns="equal weight").idxmax(axis=1)
    return table


def main():
    df = load_weekly()
    start, end = C.VALID_START, C.VALID_END
    validation = holding_weeks(df, start, end)

    # 1) validation grid: window x objective, same cap and costs (fixed split, like PredefinedSplit)
    grid = ParameterGrid({"window": C.BASELINE_WINDOWS, "mode": ["max_sharpe", "min_variance"]})
    rows, paths = [], {}
    for params in grid:
        w, mode = params["window"], params["mode"]
        strategy = markowitz_strategy(rolling_estimate(w), C.WEIGHT_CAP,
                                      min_variance=(mode == "min_variance"))
        paths[w, mode] = walk_forward(df, strategy, start, end)
        rows.append({**params, **portfolio_metrics(paths[w, mode])})
    grid_results = pd.DataFrame(rows).sort_values("net_sharpe", ascending=False, kind="stable")
    best = grid_results.iloc[0]
    selected = (int(best["window"]), best["mode"])
    fixed_key = (52, "max_sharpe")                 # comparison planned in Week 1
    fixed = paths[fixed_key]
    equal = walk_forward(df, equal_weight, start, end)

    # 2) forecast quality (ML level): 52-week rolling vs expanding historical mean
    actual = validation[C.TARGETS].set_axis(C.ASSETS, axis=1)
    mu_52, cov_52 = walk_forward_forecasts(df, rolling_estimate(52), start, end)
    mu_hist, cov_hist = walk_forward_forecasts(df, expanding_mean_estimate, start, end)
    accuracy = return_accuracy(actual, mu_52, mu_hist)
    reference_weights = paths[52, "min_variance"][C.ASSETS].to_numpy()
    daily = download_prices().loc[validation["rebalance_date"].iloc[0]:validation["target_end_date"].iloc[-1]]
    variance = variance_check(validation, reference_weights, cov_52, cov_hist, daily)
    mae = variance[["rolling_52_variance", "historical_variance"]].sub(variance["realized_variance"], axis=0).abs().mean()

    # 3) outputs
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    grid_results.to_csv(C.FIG_DIR / "week2_validation_grid.csv", index=False, float_format="%.10g")
    accuracy.to_csv(C.FIG_DIR / "week2_return_forecasts.csv", float_format="%.10g")
    variance.to_csv(C.FIG_DIR / "week2_variance_forecasts.csv", float_format="%.10g")
    comparison = {"Equal weight": equal, "Fixed 52-week max Sharpe": fixed,
                  "Selected rolling rule": paths[selected]}
    pd.DataFrame({name: portfolio_metrics(path) for name, path in comparison.items()}).T.to_csv(
        C.FIG_DIR / "week2_validation_metrics.csv", float_format="%.10g",
    )
    pd.concat(comparison, names=["strategy", "target_end_date"]).to_csv(
        C.FIG_DIR / "week2_validation_paths.csv", float_format="%.10g",
    )
    sharpe_of = {name: portfolio_metrics(path)["net_sharpe"] for name, path in comparison.items()}
    summary = {
        "weeks": len(validation),
        "first_trade": str(validation["rebalance_date"].iloc[0].date()),
        "last_outcome": str(validation["target_end_date"].iloc[-1].date()),
        "cap": C.WEIGHT_CAP, "cost_bps": C.COST_BPS,
        "selected_window": selected[0], "selected_mode": selected[1],
        "variance_mae": mae.to_dict(),
        "fixed_minus_equal_sharpe": sharpe_of["Fixed 52-week max Sharpe"] - sharpe_of["Equal weight"],
        "fixed_minus_equal_95ci": paired_sharpe_interval(fixed, equal).tolist(),
        # The selected rule is the reference the Week 3 models have to beat.
        "selected_minus_equal_sharpe": sharpe_of["Selected rolling rule"] - sharpe_of["Equal weight"],
        "selected_minus_equal_95ci": paired_sharpe_interval(paths[selected], equal).tolist(),
        # The selected rule is the best of six: White's Reality Check on the same bootstrap.
        "reality_check": reality_check(list(paths.values()), equal),
        # Week 1 planned a stationary bootstrap: same check with random block lengths (mean 8 weeks).
        "selected_minus_equal_95ci_stationary": paired_sharpe_interval(paths[selected], equal, stationary=True).tolist(),
        # 8-week blocks keep volatility clusters together; 4 and 12 weeks check the choice.
        "selected_minus_equal_95ci_by_block": {
            str(k): paired_sharpe_interval(paths[selected], equal, block_weeks=k).tolist() for k in (4, 8, 12)},
    }
    with (C.FIG_DIR / "week2_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    label = f"{selected[0]} weeks, " + ("max Sharpe" if selected[1] == "max_sharpe" else "min variance")
    curves = [("Equal weight", equal, METHOD_COLORS["equal"]),
              ("52 weeks, max Sharpe", fixed, METHOD_COLORS["max_sharpe_52"])]
    if selected != fixed_key:
        curves.append((label, paths[selected], METHOD_COLORS["selected"]))
    plot_wealth(curves, validation["rebalance_date"].iloc[0])
    plot_weights(paths[selected], label)
    print(grid_results.round(4).to_string(index=False))
    print(f"Selected {label} on {len(validation)} validation weeks.")
    robust = robustness(df, paths, equal)
    robust.to_csv(C.FIG_DIR / "week2_robustness.csv", float_format="%.10g")
    print(robust.round(3).to_string())


if __name__ == "__main__":
    main()
