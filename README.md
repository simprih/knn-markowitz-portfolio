# Regime-Aware Portfolio Allocation (k-NN + Markowitz)

ESILV ML Project 2026, Financial Engineering. Team: [Sacha Audouy](https://github.com/sacha54-jpg), [Pierre Rançon](https://github.com/Pierre-gfp), [Simon Prihnenko](https://github.com/simprih).

Each week, we look for the k past weeks whose market conditions are closest to the current week and use
the returns that followed them to estimate the expected returns and the covariance of six ETFs
(SPY, EEM, IEF, LQD, GLD, VNQ). These estimates go into a Markowitz optimizer. We compare this with a
rolling-window Markowitz baseline, equal weights, a Voting ensemble (k-NN, decision tree, Lasso) and a
Gaussian hidden Markov model of regimes.

## Results

All settings were chosen on validation (2010-2016); the test period (2017-2026) was run once with frozen
settings. Same optimizer, 40% cap and 10 bps costs for every strategy.

| Strategy | Net Sharpe, validation | Net Sharpe, test |
|---|---:|---:|
| Equal weight (1/N) | 0.708 | **0.458** |
| Baseline: 104-week rolling window, min-variance | **1.482** | 0.409 |
| k-NN (k = 60, gap 52 weeks, min-variance) | 1.421 | 0.343 |
| Voting (k-NN + tree + Lasso means, max-Sharpe) | 0.861 | 0.336 |
| Gaussian HMM (3 regimes, min-variance) | 1.315 | 0.322 |

![Growth of $1 on the test period](report/figures/final_test_wealth.png)

*Growth of $1 after costs on the test period. Grey: Q4 2018, Covid 2020, 2022.*

- **Weekly expected returns are noise** (out-of-sample R2 < 0): minimum variance beats max-Sharpe in every model.
- **Similar past weeks give a better covariance** (variance error 7.0e-5 vs 8.3e-5 on the test) and weights
  that react to stress (+1.95% for the k-NN in the Covid crash, against -6.88% for 1/N), but the k-NN trades
  about 4 times more than the baseline and the costs remove the gain.
- **No difference with the baseline is significant**: k-NN minus baseline is -0.061 on validation
  (95% CI [-0.31, 0.14]) and -0.066 on the test ([-0.29, 0.12]). In 2022 stocks and bonds fell together,
  a regime the past did not contain, and every model lost 13% to 16%.

Full analysis in [`report/Report_Group_IF4.pdf`](report/Report_Group_IF4.pdf).

## Layout

| Path | Content |
|---|---|
| `requirements.txt` | pinned versions for the notebooks (Python 3.13) |
| `notebooks/01_data_preparation.ipynb` | frozen Yahoo snapshot to weekly dataset, split, leakage checks |
| `notebooks/02_eda.ipynb` | EDA, decision statistics on the pool (2005-2009) only |
| `notebooks/03_baseline.ipynb` | rolling Markowitz grid, 1/N, forecasts, bootstrap, White, robustness |
| `notebooks/04_knn.ipynb` | k-NN, 48 settings on validation, leakage checks, neighbours by regime |
| `notebooks/05_tree_lasso_voting.ipynb` | decision tree, Lasso, Voting of the mean forecasts |
| `notebooks/06_hmm.ipynb` | Gaussian HMM, filtered regime probabilities (out-of-course model) |
| `notebooks/07_feature_ablation.ipynb` | one feature removed at a time from the selected k-NN |
| `notebooks/08_final_test.ipynb` | single run on the test period (2017-2026), frozen settings |
| `notebooks/09_report_figures.ipynb` | figures of the final report, from the saved results only |
| `data/raw/yahoo_prices.csv` | frozen Yahoo download (2004-06-01 to 2026-11-26) |
| `data/processed/` | weekly dataset and the results of notebooks 04 to 08 |
| `report/Report_Group_IF4.pdf` | final report (LaTeX source: `report/final/final_report.tex`) |
| `report/presentation/` | defense slides (`Slides_Group_IF4.pptx` and a PDF export) |
| `report/week1/`, `report/week2/` | Week 1 and Week 2 reports (LaTeX source + PDF) |
| `report/figures/` | figures of the final report (`final_*`) and of the Week 2 report |
| `ai_governance/` | `CONTRIBUTIONS.md`, `PROMPT_LOG.md`, `AI_AUDIT.md` |
| `archive/week2/` | Week 2 code as submitted (`src/`, `tests/`, its `requirements.txt`) |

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
