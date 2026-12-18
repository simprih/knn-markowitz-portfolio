# Regime-Aware Portfolio Allocation (k-NN + Markowitz)

ESILV ML Project 2026, Financial Engineering. Team: Simon Prihnenko, Sacha Audouy, Pierre Rançon.

Each week, we look for the k past weeks whose market conditions are closest to the current week and use
the returns that followed them to estimate the expected returns and the covariance of six ETFs
(SPY, EEM, IEF, LQD, GLD, VNQ). These estimates go into a Markowitz optimizer. We compare this with a
rolling-window Markowitz baseline, equal weights, a Voting ensemble (k-NN, decision tree, Lasso) and a
Gaussian hidden Markov model of regimes.

## Layout

```
requirements.txt                    pinned versions for the notebooks (Python 3.13)
notebooks/01_data_preparation.ipynb frozen Yahoo snapshot -> weekly dataset, split, leakage checks
notebooks/02_eda.ipynb              EDA, decision statistics on the pool (2005-2009) only
notebooks/03_baseline.ipynb         rolling Markowitz grid, 1/N, forecasts, bootstrap, White, robustness
notebooks/04_knn.ipynb              k-NN, 48 settings on validation, leakage checks, neighbours by regime
notebooks/05_tree_lasso_voting.ipynb  decision tree, Lasso, Voting of the mean forecasts
notebooks/06_hmm.ipynb              Gaussian HMM, filtered regime probabilities (out-of-course model)
notebooks/07_feature_ablation.ipynb one feature removed at a time from the selected k-NN
notebooks/08_final_test.ipynb       single run on the test period (2017-2026), frozen settings (run on 9 Dec)
notebooks/09_report_figures.ipynb   figures of the final report, from the saved results only
data/raw/yahoo_prices.csv           frozen Yahoo download (2004-06-01 to 2026-11-26)
data/processed/                     weekly dataset and the validation results of notebooks 04 to 07
report/Report_Group_IF4.pdf         final report (LaTeX source: report/final/final_report.tex)
report/presentation/                defense slides (Slides_Group_IF4.pptx, and a PDF export)
report/week1/, report/week2/        Week 1 and Week 2 reports (LaTeX source + PDF)
report/figures/                     Week 2 figures and tables
ai_governance/                      CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
archive/week2/                      Week 2 code as submitted (src/, tests/, its requirements.txt)
```

## Run

```bash
python -m pip install -r requirements.txt
cd notebooks
jupyter nbconvert --to notebook --execute --inplace 01_data_preparation.ipynb
```

Run the notebooks in order, from the `notebooks/` folder (they read `../data/`). Notebook 01 rebuilds
the weekly dataset from the snapshot; the others read `../data/processed/weekly_dataset.csv`. Random
seeds are fixed (42). Notebooks 02 and 03 end with `assert` cells that check they give the same numbers
as the Week 2 code; notebook 08 was checked on the validation period before the test run.

## Rules

- Timing: `signal_date` (features) < `rebalance_date` (trade) < `target_end_date` (end of the label).
- A past week can be used at week t only if its next-week return is known at the signal date of t.
- Split by rebalance date: pool 2005-2009, validation 2010-2016 (all choices), test 2017-2026 (one run).
  Labels that cross a split boundary are removed.
- Same optimizer, 40% cap (or 30% in the grid), 10 bps per unit of turnover for every strategy.
- Reference to beat (validation): 104-week rolling window, minimum variance, net Sharpe 1.482.

## Week 2 code

`archive/week2/` holds the scripts and the 16 tests of the Week 2 submission. From that folder:
`pip install -r requirements.txt`, then `python -m src.run` and `python -m pytest tests -q`. It reads
and writes the same `data/` and `report/figures/` as before.
