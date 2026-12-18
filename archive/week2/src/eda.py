"""Exploratory data analysis (Week 1 figures + Week 2 pool tables).

Rule kept from Week 2 on: every statistic used to make a modelling decision
(feature redundancy, VIX thresholds, persistence -> gap g, return shape) is
computed on the initial pool only (2005-2009). Validation is kept for
parameter selection and the test period is only described, never used to decide.

Run from the project root, after src.data:  python -m src.eda
"""
import json

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.stattools import adfuller

from src import config as C
from src.data import load_weekly
from src.style import ASSET_COLORS, apply_style

apply_style()

RETURNS = [f"ret_{a}" for a in C.ASSETS]


def pool_part(df):
    """Weeks we may look at to make decisions: the initial pool (2005-2009)."""
    return df.loc[df["split"].eq("pool")]


def shade_stress(ax):
    """Grey bands on the stress episodes, dashed lines at the validation and test starts."""
    for start, end in C.STRESS_PERIODS.values():
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color="0.9", lw=0, zorder=0)
    for date in (C.VALID_START, C.TEST_START):
        ax.axvline(pd.Timestamp(date), color="0.4", lw=0.8, ls="--")


def heatmap(ax, corr, title):
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    labels = [c.replace("ret_", "") for c in corr.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)), labels, fontsize=7)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
    ax.set_title(title, fontsize=9)
    return im


# ------------------------------------------------------ Week 2 pool tables --
def pool_tables(df):
    """Feature summary, feature correlations and target distribution on the pool."""
    pool = df.loc[df["split"].eq("pool") & df["has_target"]]
    validation = df.loc[df["split"].eq("validation") & df["has_target"]]

    features = pool[C.FEATURES]
    correlations = features.corr()
    feature_summary = features.describe().T
    # Validation drift in pool standard deviations. The exported data stay in their units.
    scaler = StandardScaler().fit(features)
    validation_z = scaler.transform(validation[C.FEATURES])
    feature_summary["validation_mean_in_pool_sd"] = validation_z.mean(axis=0)

    targets = 100 * pool[C.TARGETS].set_axis(C.ASSETS, axis=1)
    target_stats = pd.DataFrame({
        "mean_pct": targets.mean(), "sd_pct": targets.std(),
        "p05_pct": targets.quantile(0.05), "p95_pct": targets.quantile(0.95),
        "positive_pct": 100 * targets.gt(0).mean(),
    })
    feature_summary.to_csv(C.FIG_DIR / "week2_pool_features.csv", float_format="%.8g")
    correlations.to_csv(C.FIG_DIR / "week2_pool_correlations.csv", float_format="%.8g")
    target_stats.to_csv(C.FIG_DIR / "week2_pool_target_summary.csv", float_format="%.8g")

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.5), layout="constrained")
    for asset, ax in zip(C.ASSETS, axes.flat):
        ax.hist(targets[asset], bins=26, histtype="step", color=ASSET_COLORS[asset], linewidth=1.2)
        ax.axvline(0, color="black", linestyle=":", linewidth=0.8)
        ax.set_title(asset, fontsize=9)
        ax.tick_params(labelsize=8)
    fig.supxlabel("Next-week total return (%)", fontsize=9)
    fig.supylabel("Number of weeks", fontsize=9)
    fig.savefig(C.FIG_DIR / "week2_pool_target_distribution.png", dpi=180)
    plt.close(fig)
    return correlations, target_stats


# ------------------------------------------------------- Week 1 figures --
def fig_asset_growth(df):
    growth = (1 + df[RETURNS]).cumprod()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.2), sharex=True, sharey=True)
    for ax, asset in zip(axes.flat, C.ASSETS):
        shade_stress(ax)
        ax.plot(growth.index, growth[f"ret_{asset}"], color=ASSET_COLORS[asset], lw=1)
        ax.set_yscale("log")
        ax.set_title(asset, fontsize=9)
    fig.suptitle("Growth of $1 (total return, log scale). Grey: stress episodes. "
                 "Dashed: validation and test start", fontsize=9)
    fig.savefig(C.FIG_DIR / "eda_asset_growth.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_features(df):
    fig, axes = plt.subplots(len(C.FEATURES), 1, figsize=(10, 12), sharex=True)
    for ax, feature in zip(axes, C.FEATURES):
        shade_stress(ax)
        ax.plot(df.index, df[feature], color="black", lw=0.8)
        ax.set_title(feature, fontsize=9, loc="left")
    fig.savefig(C.FIG_DIR / "eda_features.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_regime_correlations(df):
    """Asset correlations in calm vs stressed weeks (VIX terciles of the pool)."""
    pool = pool_part(df)
    low, high = pool["vix_level"].quantile([1 / 3, 2 / 3])
    calm = pool.loc[pool["vix_level"] <= low, RETURNS].corr()
    stress = pool.loc[pool["vix_level"] >= high, RETURNS].corr()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2))
    heatmap(axes[0], calm, f"Calm pool weeks (VIX <= {low:.1f})")
    im = heatmap(axes[1], stress, f"Stressed pool weeks (VIX >= {high:.1f})")
    fig.colorbar(im, ax=axes, shrink=0.8, label="correlation of weekly returns")
    fig.savefig(C.FIG_DIR / "eda_regime_correlations.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    off_diagonal = ~np.eye(len(C.ASSETS), dtype=bool)
    return {
        "vix_tercile_low": round(low, 2), "vix_tercile_high": round(high, 2),
        "spy_ief_calm": round(calm.loc["ret_SPY", "ret_IEF"], 3),
        "spy_ief_stress": round(stress.loc["ret_SPY", "ret_IEF"], 3),
        "mean_pairwise_corr_calm": round(calm.values[off_diagonal].mean(), 3),
        "mean_pairwise_corr_stress": round(stress.values[off_diagonal].mean(), 3),
    }


def fig_feature_corr(correlations):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = heatmap(ax, correlations, "Correlation between the features (pool 2005-2009)")
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.savefig(C.FIG_DIR / "eda_feature_correlation.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def fig_persistence(df):
    """Feature autocorrelation at 1, 13, 26 and 52 weeks (pool).

    High persistence means the closest past states are the most recent weeks,
    which is why the k-NN skips the last g weeks.
    """
    pool = pool_part(df)
    lags = [1, 13, 26, 52]
    acf = pd.DataFrame({f: [pool[f].autocorr(lag) for lag in lags] for f in C.FEATURES},
                       index=lags).T
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(C.FEATURES))
    ax.barh(y, acf[26], color="0.3", height=0.6)
    ax.set_yticks(y, C.FEATURES)
    ax.invert_yaxis()
    ax.set_xlim(-1, 1)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("autocorrelation at a 26-week lag (pool 2005-2009)")
    fig.savefig(C.FIG_DIR / "eda_feature_persistence.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return acf.round(3).to_dict(orient="index")


def fig_covariate_shift(df):
    """Feature distributions per split. The test is only described here."""
    order = ["pool", "validation", "test"]
    fig, axes = plt.subplots(1, len(C.FEATURES), figsize=(13, 3.4))
    for ax, feature in zip(axes, C.FEATURES):
        data = [df.loc[df["split"].eq(s), feature].to_numpy() for s in order]
        ax.boxplot(data, widths=0.6, showfliers=False)
        ax.set_xticks([1, 2, 3], ["pool", "val", "test"], fontsize=7)
        ax.set_title(feature, fontsize=8)
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / "eda_covariate_shift.png", dpi=180)
    plt.close(fig)
    return df.groupby("split")[C.FEATURES].mean().round(3).to_dict(orient="index")


# ---------------------------------------------------------------- tables --
def prevalence(df, vix_high):
    """Share of positive next-week returns and of stressed weeks, per split (description only)."""
    in_episode = pd.Series(False, index=df.index)
    for start, end in C.STRESS_PERIODS.values():
        in_episode |= (df.index >= start) & (df.index <= end)
    rows = {}
    for split in ["pool", "validation", "test"]:
        in_split = df["split"].eq(split)
        labelled = df.loc[in_split & df["has_target"]]
        row = {f"positive_{a}_pct": 100 * labelled[f"ret_next_{a}"].gt(0).mean() for a in C.ASSETS}
        row["vix_above_pool_tercile_pct"] = 100 * df.loc[in_split, "vix_level"].ge(vix_high).mean()
        row["vix_ge_30_pct"] = 100 * df.loc[in_split, "vix_level"].ge(30).mean()
        row["stress_episode_pct"] = 100 * in_episode[in_split].mean()
        row["weeks"] = int(in_split.sum())
        rows[split] = row
    return pd.DataFrame(rows).T


def return_stats(df):
    """Shape of the weekly returns on the pool (normality, fat tails)."""
    pool = pool_part(df)
    rows = {}
    for asset in C.ASSETS:
        r = pool[f"ret_{asset}"]
        rows[asset] = {
            "ann_vol_pct": 100 * r.std() * np.sqrt(52),
            "skew": stats.skew(r), "excess_kurtosis": stats.kurtosis(r),
            "jarque_bera_p": stats.jarque_bera(r).pvalue,
            "worst_week_pct": 100 * r.min(),
        }
    return pd.DataFrame(rows).T


def stationarity(df):
    """ADF test per feature on the pool (H0: unit root)."""
    pool = pool_part(df)
    rows = {}
    for feature in C.FEATURES:
        stat, p_value, *_ = adfuller(pool[feature].to_numpy(), autolag="AIC", result_object=False)
        rows[feature] = {"adf_stat": stat, "p_value": p_value}
    return pd.DataFrame(rows).T


def main():
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    df = load_weekly()
    correlations, target_stats = pool_tables(df)

    fig_asset_growth(df)
    fig_features(df)
    fig_feature_corr(correlations)
    summary = {"regime_correlations": fig_regime_correlations(df)}
    summary["vix_spy_vol_corr_pool"] = round(correlations.loc["vix_level", "spy_vol_12w"], 3)
    summary["feature_autocorr"] = fig_persistence(df)
    summary["feature_mean_by_split"] = fig_covariate_shift(df)

    prev = prevalence(df, summary["regime_correlations"]["vix_tercile_high"])
    prev.round(1).to_csv(C.FIG_DIR / "eda_prevalence.csv")
    rs = return_stats(df)
    rs.round(4).to_csv(C.FIG_DIR / "eda_return_stats.csv")
    st = stationarity(df)
    st.round(4).to_csv(C.FIG_DIR / "eda_stationarity.csv")
    summary["prevalence"] = prev.round(1).to_dict(orient="index")
    summary["return_stats"] = rs.round(3).to_dict(orient="index")
    summary["adf"] = st.round(3).to_dict(orient="index")
    with (C.FIG_DIR / "eda_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print(target_stats.round(2).to_string())
    print("Pool correlation (VIX level, SPY volatility):", summary["vix_spy_vol_corr_pool"])
    print("Regimes:", summary["regime_correlations"])


if __name__ == "__main__":
    main()
