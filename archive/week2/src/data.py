"""Rebuild the weekly data from the Week 1 Yahoo Finance snapshot."""
import json
import sys

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from src import config as C


def download_prices(refresh=False):
    """Use the frozen CSV by default. This is the source for the reported results."""
    if C.RAW_PRICES.is_file() and not refresh:
        return pd.read_csv(C.RAW_PRICES, index_col=0, parse_dates=True)

    import yfinance as yf

    end = pd.Timestamp(C.STUDY_END) + pd.Timedelta(days=1)
    quotes = yf.download(
        C.ASSETS + C.INDICATORS, start=C.DOWNLOAD_START, end=end.date().isoformat(),
        interval="1d", auto_adjust=False, multi_level_index=True, group_by="column",
        ignore_tz=True, progress=False, threads=False, timeout=20,
    )
    if quotes.empty:
        raise ValueError("Yahoo Finance returned an empty download.")
    assets = quotes["Adj Close"].reindex(columns=C.ASSETS)
    indicators = quotes["Close"].reindex(columns=C.INDICATORS)
    daily = pd.concat([assets, indicators], axis=1).sort_index()
    if daily.isna().all().any() or daily.index.has_duplicates:
        raise ValueError("Yahoo Finance returned an incomplete or duplicated series.")
    return daily


def weekly_schedule(sessions):
    """Pair each week's last NYSE session with the preceding session."""
    sessions = sessions.to_series()
    dates = pd.DataFrame({"rebalance_date": sessions, "signal_date": sessions.shift(1)})
    dates = dates.resample("W-FRI").last()
    dates.index.name = "week_end"
    return dates


def trading_sessions(start, end):
    return mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end).index


def market_features(signal_quotes):
    """Eight Week 1 features, sampled at the signal close."""
    returns = signal_quotes[C.ASSETS].pct_change(fill_method=None)
    returns_12w = signal_quotes[C.ASSETS].pct_change(C.WINDOW, fill_method=None)
    vix, tnx, irx = (signal_quotes[ticker] for ticker in C.INDICATORS)
    spy_window = returns["SPY"].rolling(C.WINDOW)
    features = pd.DataFrame({
        "vix_level": vix,
        "vix_change_4w": vix.diff(C.VIX_CHANGE_WINDOW),
        "spy_mom_12w": returns_12w["SPY"],
        "spy_vol_12w": spy_window.std(),
        "corr_spy_ief_12w": spy_window.corr(returns["IEF"]),
        "yield_curve": tnx - irx,
        "short_rate_change_12w": irx.diff(C.WINDOW),
        "credit_12w": returns_12w["LQD"] - returns_12w["IEF"],
    })
    return features


def build_dataset(refresh=False):
    """Return all usable weekly states and a report of data quality."""
    daily = download_prices(refresh).sort_index()
    if daily.index.has_duplicates:
        raise ValueError("Resolve duplicate dates in the snapshot before resampling.")
    if (daily[C.ASSETS + ["^VIX"]] <= 0).any().any():
        raise ValueError("ETF prices and VIX levels must be positive.")
    daily = daily.replace([np.inf, -np.inf], np.nan)

    sessions = trading_sessions(daily.index.min(), C.STUDY_END)
    on_sessions = daily.reindex(sessions)
    dates = weekly_schedule(sessions)
    signal_quotes = on_sessions.reindex(dates["signal_date"]).set_axis(dates.index)
    execution_prices = on_sessions[C.ASSETS].reindex(dates["rebalance_date"]).set_axis(dates.index)
    returns = execution_prices.pct_change(fill_method=None).set_axis(C.RETURNS, axis=1)
    next_returns = returns.shift(-1).set_axis(C.TARGETS, axis=1)

    dates["target_end_date"] = dates["rebalance_date"].shift(-1)
    df = pd.concat([dates, market_features(signal_quotes), returns, next_returns], axis=1)
    df["rf_weekly"] = signal_quotes["^IRX"] / 100 / 52
    df = df.loc[C.STUDY_START:C.STUDY_END].copy()

    # Split by actual trading dates. Reject a label ending in another split.
    pool = df["rebalance_date"] <= C.POOL_END
    validation = df["rebalance_date"].between(C.VALID_START, C.VALID_END)
    df["split"] = np.select([pool, validation], ["pool", "validation"], default="test")
    crosses_boundary = df["split"].ne(df["split"].shift(-1)) & df["target_end_date"].notna()
    df["has_target"] = df[C.TARGETS].notna().all(axis=1) & ~crosses_boundary
    df.loc[~df["has_target"], C.TARGETS] = np.nan

    required = C.FEATURES + C.RETURNS + ["rf_weekly"]
    missing_states = df[required].isna().any(axis=1)
    study_sessions = on_sessions.loc[C.STUDY_START:C.STUDY_END]
    raw_returns = study_sessions[C.ASSETS].pct_change(fill_method=None)
    max_moves = raw_returns.abs().stack().sort_values(ascending=False)
    report = {
        "snapshot_first_date": str(daily.index[0].date()),
        "snapshot_last_date": str(daily.index[-1].date()),
        "duplicate_dates": 0,
        "dates_outside_nyse_in_study": len(daily.loc[C.STUDY_START:C.STUDY_END].index.difference(sessions)),
        "missing_daily_on_nyse": study_sessions.isna().sum().to_dict(),
        "missing_rate_dates_on_nyse": study_sessions.index[study_sessions[C.INDICATORS[1:]].isna().any(axis=1)].strftime("%Y-%m-%d").tolist(),
        "daily_moves_above_10pct": raw_returns.abs().gt(0.10).sum().to_dict(),
        "largest_daily_move": {
            "asset": max_moves.index[0][1],
            "date": str(max_moves.index[0][0].date()),
            "return": float(raw_returns.at[max_moves.index[0][0], max_moves.index[0][1]]),
        },
        "calendar_weeks": len(df),
        "incomplete_states": int(missing_states.sum()),
        "boundary_dates": df.index[crosses_boundary].strftime("%Y-%m-%d").tolist(),
    }
    df = df.loc[~missing_states]
    report["states"] = len(df)
    report["labelled_weeks"] = df.groupby("split")["has_target"].sum().to_dict()
    if refresh or not C.RAW_PRICES.is_file():
        if missing_states.any():
            raise ValueError("The refreshed series would leave incomplete weekly states.")
        C.RAW_DIR.mkdir(parents=True, exist_ok=True)
        saved = C.RAW_PRICES.with_suffix(".tmp")
        daily.to_csv(saved)
        saved.replace(C.RAW_PRICES)
    return df, report


def main():
    df, quality = build_dataset(refresh="--refresh" in sys.argv)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED_DIR / "weekly_dataset.csv")
    df.loc[df["has_target"]].to_csv(C.PROCESSED_DIR / "weekly_supervised.csv")
    with (C.PROCESSED_DIR / "data_quality.json").open("w", encoding="utf-8") as file:
        json.dump(quality, file, indent=2)
    print("Clean states:", len(df), "| Labelled weeks:", quality["labelled_weeks"])


def load_weekly():
    dates = ["week_end", "signal_date", "rebalance_date", "target_end_date"]
    return pd.read_csv(
        C.PROCESSED_DIR / "weekly_dataset.csv", index_col="week_end", parse_dates=dates,
    )


if __name__ == "__main__":
    main()
