# Data quality and EDA findings (Week 1, updated in Week 2)

All the numbers below come from `python -m src.data` and `python -m src.eda` (outputs in `report/figures/`).
Since Week 2, anything we use to make a modelling decision is computed on the initial pool only
(2005-2009). The validation weeks (2010-2016) are used to choose the parameters, so we don't look at them
before. The test period (2017-2026) is only described, never used to choose anything.

## Dataset

* 1,142 weekly states, from 7 Jan 2005 to 20 Nov 2026. The snapshot was downloaded on 27 Nov 2026.
* Timing (changed in Week 2): we rebalance at the last NYSE close of each week, and the features only use
  data up to the session before (the signal date). The target is the return from one rebalance close to the next.
* Split by rebalance date: pool 2005-2009, validation 2010-2016, test 2017-2026. Labelled weeks: 260 / 364 / 515.
  A label that would end in the next split is removed.
* Assets: SPY, EEM, IEF, LQD, GLD, VNQ. We use Yahoo's adjusted close, so returns include dividends.
  Indicators: ^VIX, ^TNX, ^IRX.
* 8 features (listed in `config.FEATURES`). The targets are the next-week returns of each ETF, and the
  risk-free rate is ^IRX / 100 / 52.

## Data quality

| Check | What we found | What we did |
|---|---|---|
| Last week (23-27 Nov) | not finished at download time | dropped, last full week = 20 Nov |
| Duplicated dates | 0 | nothing to fix |
| Missing ETF closes on NYSE days | 0 | nothing to fix |
| Missing yields (^TNX, ^IRX) | 5 days each, bond market holidays (e.g. 11 Nov 2016) | no fill needed: every signal date has all its quotes |
| Daily moves above 10 % | 39, mostly EEM and VNQ; the largest is +22.8 % for EEM on 13 Oct 2008 | kept, they are real market events |
| Yahoo re-adjusts past prices after each dividend | results would change from one run to the next | download frozen in `data/raw/yahoo_prices.csv` |

## What we learned from the data (pool 2005-2009)

1. The stock-bond relation changes with the regime (`eda_regime_correlations.png`). The correlation of
   weekly SPY and IEF returns is +0.13 in calm weeks (VIX <= 13.2) but -0.24 in stressed weeks
   (VIX >= 23.4). Other pairs move too: SPY-VNQ goes from 0.60 to 0.78 and SPY-EEM from 0.76 to 0.86.
   This is the main motivation of the project.
2. Returns are not Gaussian (`eda_return_stats.csv`). Jarque-Bera rejects normality for all 6 ETFs, and
   excess kurtosis goes from 1.0 (IEF) to 13.6 (LQD, mostly because of 2008). We keep these outliers. It's
   also why we shrink the covariance with Ledoit-Wolf and why we look at drawdowns, not just the Sharpe ratio.
3. Two features overlap: vix_level and spy_vol_12w have a correlation of 0.874 (`eda_feature_correlation.png`).
   In the Euclidean distance, volatility is basically counted twice, so the feature ablation will test
   removing one of them.
4. The features are persistent (`eda_feature_persistence.png`). At a 26-week lag, the autocorrelation is
   still 0.82 for the yield curve, 0.39 for the VIX and 0.37 for the short-rate change. So if the k-NN can
   search all past weeks, it will mostly pick the last few weeks. That's why we skip the most recent g weeks.
5. Targets and prevalence (`week2_pool_target_distribution.png`, `eda_prevalence.csv`). Between 51 % and 63 %
   of next-week returns are positive, depending on the ETF and the period. Stressed weeks (VIX >= 23.4) are
   33 % of the pool, 15 % of validation and 19 % of test, and really extreme weeks (VIX >= 30) are 15 %, 6 %
   and 6 %. Those are the weeks where the k-NN will have the fewest good neighbours.
6. The test period doesn't look like the past (`eda_covariate_shift.png`, `eda_stationarity.csv`). The yield
   curve is not stationary on the pool (ADF p = 0.94): its mean is 1.40 in the pool, 2.28 in validation and
   0.46 in test, and the SPY-IEF correlation averages -0.26, -0.43 and -0.01. Some test weeks may not have
   close neighbours at all, so we'll track the average neighbour distance and try dropping some features.

## What changed since Week 1

In Week 1 these statistics were computed on 2005-2016 (pool + validation). We moved to the pool only in
Week 2 (see AI_AUDIT #4), so some numbers changed: VIX-SPY volatility correlation 0.86 -> 0.874, LQD
kurtosis 14 -> 13.6, VIX thresholds 14.0 / 19.6 -> 13.2 / 23.4, SPY-IEF in calm / stressed weeks
-0.01 / -0.39 -> +0.13 / -0.24. The conclusions stay the same.
