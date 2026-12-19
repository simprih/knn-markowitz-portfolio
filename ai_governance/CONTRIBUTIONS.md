# CONTRIBUTIONS - ownership matrix

One owner per module. Each owner has to be able to explain every function, parameter and library call
of their own module at the oral (rubric item 5). Each module also has a reviewer from the team.

| Module | Files | Owner | Reviewer | Status |
|---|---|---|---|---|
| 1. Data pipeline, features, EDA, feature ablation | `notebooks/01_data_preparation.ipynb`, `02_eda.ipynb`, `07_feature_ablation.ipynb` (Week 2: `archive/week2/src/data.py`, `eda.py`) | Sacha Audouy | Pierre Rançon | Notebooks 01, 02 and 07 drafted with AI (PROMPT_LOG #6), reviewed by Sacha on 9 Dec with ChatGPT assistance. Feature ablation results checked; all 8 features retained.| 
| 2. Walk-forward engine, optimizer, baseline (+ window tuning), 1/N, metrics | `notebooks/03_baseline.ipynb` (Week 2: `archive/week2/src/backtest.py`, `baseline.py`, `metrics.py`, `evaluate.py`) | Pierre Rançon | Simon Prihnenko | Week 2: Pierre's engine (PROMPT_LOG #5). Notebook 03 rewrites it in simple loops and gives the same numbers. |
| 3. Models: k-NN, decision tree, Lasso, Voting ensemble, grid search | `notebooks/04_knn.ipynb`, `05_tree_lasso_voting.ipynb` | Simon Prihnenko | Sacha Audouy | Week 3, drafted with AI (PROMPT_LOG #6). |
| 4. Model outside the course: Gaussian HMM of regimes (Ang & Bekaert, 2002) | `notebooks/06_hmm.ipynb` | Pierre Rançon | Simon Prihnenko | Week 3, drafted with AI (PROMPT_LOG #6), reviewed by Pierre on 9 Dec (reran from scratch, same numbers, no leakage; AI_AUDIT #11). |
| 5. Final test (shared) | `notebooks/08_final_test.ipynb` | whole team | whole team | Week 4: one run, after the review of notebooks 06 and 07. |

## Design decisions made by us, not by the AI

The AI drafted parts of the code. These choices were made by the team, and each one can be traced in
`PROMPT_LOG.md` or `AI_AUDIT.md`.

| Student | Decisions |
|---|---|
| Sacha Audouy | Switch from Bloomberg to Yahoo Finance; credit indicator built from LQD and IEF; label crossing the validation/test boundary removed (AI_AUDIT #3, #8). |
| Pierre Rançon | Own engine with `estimate(past)` so that every model plugs in the same way; `known_past` information cutoff; minimum-variance fallback when no portfolio beats cash; robustness checks (AI_AUDIT #7). |
| Simon Prihnenko | HMM kept as the required out-of-course model; minimum-variance objective added to the baseline grid; the best validation rule as the reference for Week 3; EDA decisions on the pool only; one colour theme for all figures (AI_AUDIT #5, #6). |

The report and oral presentation are shared tasks. The owners above indicate team responsibilities.
Each student records their own contributions and checks.

Everyone writes at least one entry in `PROMPT_LOG.md` and one in `AI_AUDIT.md` (otherwise -2 pts per student).

## Change log

| Date | Who | What |
|---|---|---|
| 2026-11-27 | Pierre (with AI help, see PROMPT_LOG #1) | First version of module 1 for the 6-ETF universe; week 1 specification corrected. Sacha to review it and take ownership. |
| 2026-11-27 | Simon | Back to 3 owners, one per student: tree, Lasso and Voting go to module 3, feature ablation to module 1, the HMM (required outside-the-course model) to Pierre. EDA statistics now computed on 2005-2016 only, with the target distribution and prevalence added. |
| 2026-12-03 | Sacha (with ChatGPT, see PROMPT_LOG #4) | Part 2 draft: data checks, baseline, evaluation, tests and report. |
| 2026-12-04 | Simon | Review of Part 2: reran the tests and the pipeline (same numbers). The 104-week minimum-variance rule becomes the reference for Week 3, with its bootstrap interval; wealth figure added to the report. Week 1 EDA figures back in `src/eda.py`, all decision statistics on the pool (2005-2009), `eda_findings.md` updated. |
| 2026-12-04 | Pierre (with Claude, see PROMPT_LOG #5) | Module 2: the Part 2 engine (`estimate_moments`, `markowitz_weights`, `portfolio_path`) replaced by my Week 2 engine, kept the Part 2 timing (signal at the previous session), costs (one-way turnover after drift, 10 bps on the first purchase), grid, R2 benchmark and 8-week block bootstrap. Max-Sharpe now falls back to minimum variance when no portfolio beats cash (AI_AUDIT #7). 12 tests pass. |
| 2026-12-04 | Sacha (with ChatGPT, see PROMPT_LOG #3) | Module 1. I reviewed how we handle returns that cross from validation into the test period (AI_AUDIT #3). When the Bloomberg export returned `#N/A`, I suggested switching to Yahoo Finance in Python. We used LQD and IEF to build the 12-week credit indicator (AI_AUDIT #8). |
| 2026-12-04 | Pierre (with Claude, see PROMPT_LOG #5) | Module 2: robustness check of the baseline (costs, cap, sub-periods) and bootstrap block length; report updated; prompt template for Week 3 added to `PROMPT_LOG.md`. |
| 2026-12-04 | Simon | Figures: `src/style.py` (one colour per method and per ETF for Weeks 2 to 4), Sharpe in the wealth legend, new figure of the selected rule's weights in the report. |
| 2026-12-04 | Simon (module 2, to be reviewed by Pierre) | After Sacha's review: `reality_check` in `src/metrics.py` (White, 2000), because the selected rule is the best of six. Best gain +0.77, p = 0.01, selection-aware interval [+0.24, +1.34]; one new test; one sentence in the report. |
| 2026-12-04 | Simon (module 2, to be reviewed by Pierre) | After Pierre's review: `stationary=True` option in `paired_sharpe_interval` (Politis and Romano, 1994), the bootstrap planned in Week 1. Selected rule vs equal weights: [+0.23, +1.39] against [+0.22, +1.34] with fixed 8-week blocks; one new test; one sentence in the report. |
| 2026-12-09 | Simon (with Claude, see PROMPT_LOG #6) | Whole project moved to Jupyter notebooks, in the style of our lab notebooks. Notebooks 01 to 03 give the same numbers as the Week 2 code (`assert` cells). Week 3: k-NN grid (04), tree, Lasso and Voting (05), HMM (06), feature ablation (07), all chosen on validation only. Notebook 08 written and checked on validation, not run on the test yet. The Week 2 scripts and tests are kept in `archive/week2/`. |
| 2026-12-09 | Pierre (module 4) | Review of notebook 06: reran it, same numbers, filtered probabilities checked, no leakage. Interpretation corrected (old covariance, not imprecise), limit on regimes estimated from features added, AI_AUDIT #9 completed and #11 added. |
| 2026-12-09 | Sacha (module 1, with ChatGPT assistance) | Review of notebooks 01, 02 and 07. Checked data preparation, EDA and feature ablation results. All 8 features retained, as no removal significantly improves the Sharpe ratio. |
| 2026-12-09 | Simon (team decision) | After Pierre's and Sacha's OK: notebook 06 comment fixed, then notebook 08 run once on the test period (2017-2026) with the frozen settings. Results reported as they are: 1/N 0.4585, baseline 0.4087, k-NN 0.3426, Voting 0.3358, HMM 0.3221 (net Sharpe), no significant difference. |
| 2026-12-09 | Simon (with Claude, PROMPT_LOG #6) | Final report (`report/Report_Group_IF4.pdf`, LaTeX source in `report/final/`) and notebook 09 for its figures. The Week 2 report stays in `report/week2/`. |
| 2026-12-19 | Pierre (review), Simon | Full rerun on another machine by Pierre: optimizer status 8 accepted in `solve()` (notebooks 03 to 08, results unchanged, AI_AUDIT #12); report section 9 sentence on validation crises corrected; slide 5 correlation label clarified (validation vs test). |
