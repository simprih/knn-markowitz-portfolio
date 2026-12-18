"""Calendar, split and leakage checks for the data used in the report."""
import numpy as np
import pandas as pd

from src import config as C
from src.data import build_dataset, download_prices, market_features, trading_sessions, weekly_schedule


DF, QUALITY = build_dataset()
PX = download_prices()


def test_calendar_and_labels_use_real_execution_dates():
    assert DF.index.is_monotonic_increasing and DF.index.is_unique
    assert (DF.index.weekday == 4).all()
    assert (DF["signal_date"] < DF["rebalance_date"]).all()
    holiday = DF.loc["2019-04-19"]
    assert holiday["rebalance_date"] == pd.Timestamp("2019-04-18")
    assert holiday["signal_date"] == pd.Timestamp("2019-04-17")
    labelled = DF.loc[DF["has_target"]]
    open_px = PX.loc[labelled["rebalance_date"], C.ASSETS].to_numpy()
    close_px = PX.loc[labelled["target_end_date"], C.ASSETS].to_numpy()
    np.testing.assert_allclose(labelled[C.TARGETS], close_px / open_px - 1, atol=1e-13)
    assert not DF["has_target"].iloc[-1]


def test_signal_precedes_execution_even_on_missing_rate_days():
    friday = DF.loc["2016-11-11"]
    assert pd.isna(PX.loc["2016-11-11", "^TNX"])
    assert friday["signal_date"] == pd.Timestamp("2016-11-10")
    quote = PX.loc["2016-11-10"]
    assert friday["yield_curve"] == quote["^TNX"] - quote["^IRX"]
    assert friday["vix_level"] == quote["^VIX"]


def test_credit_feature_matches_raw_etf_prices():
    sessions = trading_sessions(PX.index.min(), C.STUDY_END)
    schedule = weekly_schedule(sessions)
    prices = PX[["LQD", "IEF"]].reindex(schedule["signal_date"])
    prices.index = schedule.index

    lqd_return = prices["LQD"] / prices["LQD"].shift(12) - 1
    ief_return = prices["IEF"] / prices["IEF"].shift(12) - 1
    expected = (lqd_return - ief_return).loc[DF.index]
    np.testing.assert_allclose(DF["credit_12w"], expected, rtol=0, atol=1e-12)


def test_all_features_use_only_observable_rows():
    t = pd.Timestamp("2014-06-06")
    dates = weekly_schedule(trading_sessions(PX.index.min(), C.STUDY_END))
    changed = PX.copy()
    changed.loc[changed.index >= DF.loc[t, "rebalance_date"]] *= 7
    quotes = changed.reindex(dates["signal_date"]).set_axis(dates.index)
    pd.testing.assert_frame_equal(
        DF.loc[:t, C.FEATURES], market_features(quotes).loc[DF.index[DF.index <= t], C.FEATURES],
    )


def test_label_does_not_cross_a_split():
    boundary = DF.loc["2016-12-30"]
    assert boundary["split"] == "validation"
    assert boundary["target_end_date"] == pd.Timestamp("2017-01-06")
    assert not boundary["has_target"]
    assert boundary[C.TARGETS].isna().all()

    pool, validation, test = [
        DF.loc[DF["split"].eq(name) & DF["has_target"]] for name in ("pool", "validation", "test")
    ]
    assert pool["target_end_date"].max() < validation["rebalance_date"].min()
    assert validation["target_end_date"].max() < test["rebalance_date"].min()
    assert DF.loc[~DF["has_target"], C.TARGETS].isna().all().all()
    assert QUALITY["labelled_weeks"] == {"pool": 260, "validation": 364, "test": 515}


def test_required_columns_are_finite_in_clean_export():
    assert np.isfinite(DF[C.FEATURES + C.RETURNS + ["rf_weekly"]]).all().all()
    assert np.isfinite(DF.loc[DF["has_target"], C.TARGETS]).all().all()
