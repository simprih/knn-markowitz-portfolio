# AI audit

Mistakes we found in AI-assisted drafts, how we fixed them and how we checked the fix. Individual
entries: Sacha Audouy (#3, #8), Simon Prihnenko (#5, #6, #9, #10), Pierre Rançon (#7, #11, #12). Entries #1 to #4 come
from the Week 1 drafts (PROMPT_LOG #1). Files and tests named in entries #1 to #8 are the Week 2 code, now in
`archive/week2/`; since Week 3 the same checks are `assert` cells in the notebooks.

## 1. Trading at the close used to build the signal

Evidence: the Week 1 spec said the weights "use data up to the Friday close of week t, are executed at that close".

Root cause: the decision and the trade had the same timestamp. But you only know a closing price after the orders for that close have been sent.

Fix: `src/data.py` now stores the previous session as the signal date, and `known_past` in `src/backtest.py` hides every return that isn't finished at that date.

Check: `test_all_features_use_only_observable_rows` and `test_execution_close_and_future_cannot_change_forecast` change the prices and returns from the execution day on. The features and forecasts stay the same.

## 2. Mixing observations from different closes

Evidence: the Week 1 pipeline used `daily.resample("W-FRI").last()`, which takes the last available value of each column separately.

Root cause: when a yield is missing on a Friday (11 November 2016 for example), pandas pairs Thursday's yield with Friday's ETF prices without any warning.

Fix: `src/data.py` takes the real trading dates from the NYSE calendar, and all the columns of a row come from the same signal date.

Check: `test_signal_precedes_execution_even_on_missing_rate_days` (10 November 2016) and `test_calendar_and_labels_use_real_execution_dates` (Good Friday week, 2019).

## 3. A validation label ending in the test period (Sacha Audouy)

Evidence: the Week 1 pipeline set `has_target` from the shifted return, and the split from the Friday date only.

Root cause: each row has two dates, the decision and the end of its label. The code never checked in which split the label ends.

Impact: I noticed that the 30 December 2016 row is in validation but its return uses prices from 6 January 2017, in the test period. Test prices would then have played a part in choosing our strategy.

Fix: the dataset now stores the rebalance date and the label end date, and a label that crosses a split is removed.

Check: on that row, the six targets are empty and `has_target=False`. `test_label_does_not_cross_a_split` checks the boundary and the 260 / 364 / 515 labelled weeks.

## 4. Using the full development sample for early feature decisions

Evidence: the Week 1 EDA used `df[df["split"] != "test"]`, so the "training" statistics also included the validation years up to 2016.

Root cause: two periods with different roles were mixed. A statistic on 2005-2016 is not something we could know in January 2010.

Fix: `src/eda.py` computes every statistic used for a decision on the 2005-2009 pool, and the scaler is fitted on the pool only.

Check: the pool tables have 260 labelled rows, and the VIX / SPY volatility correlation is 0.874 (`week2_pool_correlations.csv`).

## 5. Treating the out-of-course model as optional (Simon Prihnenko)

Evidence: an AI answer told me that no model outside the course was required.

Root cause: it took my request to stay close to the labs as the full list of requirements.

Fix: I checked the project guidelines. Step 3 (items 6 and 7) asks for a method outside the course with a scientific reference, so we kept the Gaussian HMM (Ang and Bekaert, 2002) for Week 3.

Check: Step 3 of the guidelines, see PROMPT_LOG #2.

## 6. Baseline grid without the minimum-variance objective (Simon Prihnenko)

Evidence: the first Week 2 baseline only tuned the window (26, 52 or 104 weeks) for max-Sharpe.

Root cause: the prompt asked for "a rolling Markowitz baseline" without saying which objective. With max-Sharpe only, we could not see how much the noisy mean forecast was costing us.

Impact: the rolling mean has a negative out-of-sample R2 for all six ETFs. The k-NN would have been compared with 0.70 (52-week max-Sharpe), while a rule that ignores the mean reaches 1.48. Any "gain" of the k-NN could then just come from dropping the mean.

Fix: the grid now has both objectives, and the reference is the rule with the best net validation Sharpe.

Check: I reran `python -m src.run`. In `week2_validation_grid.csv`, minimum variance beats max-Sharpe for every window (1.11 vs 0.62, 1.26 vs 0.70, 1.48 vs 1.32). Against equal weights the selected rule gains +0.77, with a 95% interval of [+0.22, +1.34].

## 7. Max-Sharpe rewarding volatility when no portfolio beats cash (Pierre Rançon)

Evidence: when no portfolio had a positive expected excess return, the Part 2 optimizer (`best_corner`) still maximized the Sharpe ratio. The AI-written test even expected the corner [0, 0, 0, 0.2, 0.4, 0.4] instead of equal weights.

Root cause: with a negative numerator, more volatility makes the Sharpe ratio less negative. So the rule picked the riskiest portfolio in the very weeks where it expected losses.

Impact: this happens in 5 of the 364 validation weeks with a 52-week window and in 12 with 26 weeks (forecast volatility 6.5% against 5.4% for minimum variance).

Fix: in that case, `max_sharpe_weights` in `src/backtest.py` now holds the minimum-variance portfolio.

Check: the test now expects equal weights, and `test_optimizers_beat_a_random_search` compares both objectives with random capped portfolios. Only the 52-week (0.661 to 0.698) and 26-week (0.646 to 0.625) max-Sharpe results change.

## 8. A Bloomberg export with headers but no numbers (Sacha Audouy)

Evidence: I could see the headers on Feuil1, but the Bloomberg formula still returned `#N/A`.

Root cause: the AI checked cells A1 and A6 to confirm the table was there. Those cells are labels, so they show up even when the `BDH` request fails.

Impact: the credit indicator would have had no data, and replacing the error by zero would have created a fake signal.

Fix: we switched to the frozen Yahoo prices. `credit_12w` is the 12-week LQD return minus the 12-week IEF return.

Check: on 11 November 2016, LQD returns -3.4549% and IEF -3.9699%, so the difference is +0.5150 points, stored as 0.005150. `test_credit_feature_matches_raw_etf_prices` does the same check on every row.

## 9. HMM regime numbers that change at every refit (Simon Prihnenko)

Evidence: in the first version of notebook 06, the table of validation weeks by regime gave regime 1 a
mean VIX of 21.4 and regime 2 a mean VIX of 19.0, with 37 regime changes.

Root cause: hmmlearn numbers the regimes in the order the EM finds them. The model is refitted every 13
weeks, so "regime 2" is not the same regime from one refit to the next.

Impact: the portfolio was not affected (each week only compares weeks labelled by the same model), but
the regime table and the number of regime changes were wrong.

Fix: at each refit, the regimes are sorted by their mean VIX (0 = calmest).

Check: the net Sharpe is the same before and after (1.3145). The regimes now go from calm to stressed
(mean VIX 15.9, 17.0, 27.4) and change 29 times. 8 of these 29 changes fall on a refit week, so part of
them comes from refitting the model, not from the market (notebook 06, Part 4).

## 10. Interpretations not backed by the printed output (Simon Prihnenko)

Evidence: the first drafts said that IEF does not fall in the stress episodes (notebook 02), that all
the random starts of the HMM reach the same likelihood, and that its stressed regime starts in 2007-2008
(notebook 06).

Root cause: the AI wrote the text from what usually happens, not from the cells. In 2022 IEF lost
15.2 %, one HMM start stops at -1522.4 instead of -1403.3, and the stressed regime starts on 2008-09-19.

Fix: one cell now prints the return of each ETF in each stress episode, another prints the dates of the
stressed regime, and the three sentences were rewritten from these outputs.

Check: every number in the interpretation cells now appears in the output just above it.

## 11. "Less precise covariance": an HMM explanation the numbers do not support (Pierre Rançon)

Evidence: the AI-written interpretation of notebook 06 said that grouping weeks by regime "gives a less
precise covariance than the last 104 weeks", to explain why the HMM (1.3145) is below the baseline (1.482).

Root cause: the AI explained a lower Sharpe with the most usual story, without a cell that measured it.
When I reran the notebook, the calm and middle regimes use more weeks than the baseline (214.5 and 184.2
on average against 104), and the variance error depends on the portfolio: higher for the HMM on the
baseline's weights (4.54e-05 against 4.09e-05), lower on the HMM's own weights (4.02e-05 against 4.60e-05).

Impact: the report would have given a wrong reason for the result, and a wrong idea for future work.

Fix: one cell now prints the mean age of the weeks used in each regime and the variance error on both
portfolios. The gap comes mostly from the return (6.38 % against 7.00 % per year, volatility 4.72 % against
4.57 %), and the calm regime uses weeks that are 5.9 years old on average: the covariance is old, not
imprecise. The Limits paragraph also says that Ang and Bekaert estimate regimes on returns, we on features.

Check: every number above is printed in notebook 06, Part 4, and the Sharpe ratios are unchanged.

## 12. An optimizer check that crashes on another machine (Pierre Rançon)

Evidence: when I reran all the notebooks from scratch on Linux with `requirements.txt`, notebook 04 stopped
in the grid search: `assert res.success` failed for max-Sharpe with a 30% cap on one week. SLSQP returned
"Positive directional derivative for linesearch" (status 8) although the weights it found were valid.

Root cause: the AI-written `solve()` treated every non-success status as a failure. Status 8 depends on
tiny floating-point differences between machines, so the notebook ran on Simon's laptop but not on mine.

Impact: anyone rerunning the project, including the grader, would have seen notebook 04 crash.

Fix: `solve()` now also accepts status 8 when the weights still sum to 1. The same function is used in
notebooks 03 to 08, so it was fixed in all of them.

Check: notebooks 03 to 08 were rerun after the fix and every result file in `data/processed/` is
byte-identical to before; on my machine the ten best k-NN settings are unchanged.

