# PROMPT_LOG - high-stakes AI interactions

Six entries, at least one per student. We used AI (Claude, ChatGPT) as a coding tool: it drafted most of
the code and part of the text. The decisions were ours, and we checked every AI suggestion before
keeping it. Each entry says who decided what. In order, the entries show our prompts getting more precise.

---

## #1 - Week 1 pipeline and spec review (25-27 Nov, Pierre Rançon, Claude)

Prompt (verbatim, in French): "on fait la week 1 ?", then "voici le premier compte rendu qu'est ce que
tu en penses ?"

No constraints given: no schema, no leakage rule. Output: a review of our report, `src/data.py`,
`src/eda.py` and 5 tests. Checked: the tests recompute the targets from the snapshot.

Our decision: keep the six ETFs and the eight features of our spec, and freeze the data in one snapshot
so that every result can be reproduced. The timing and split rules had to be fixed later
(AI_AUDIT #1 to #3), because the prompt was too vague.

---

## #2 - Spec review and Week 2 review (23 Nov - 4 Dec, Simon Prihnenko, Claude)

Prompts (verbatim, in French), from vague to precise: "regarde ce qu'on a et dis moi ce que tu en
penses", then "d'ou viennent les résultats que tu donnes [...] tu donnes des ciffres meme avant d'avoir
fait quelqu'onque code", then "il faut aller chercher TOUS les points du barème" (rubric attached).

Constraints added along the way: methods seen in the labs only, no number without code behind it.
Output: the EDA code and a review of the Week 2 engine.

Our decision: EDA statistics on the 2005-2009 pool only, since validation is used for tuning; compare
our models with the best baseline, not only with the planned one; keep the HMM, against the AI's advice
that no out-of-course model was needed (AI_AUDIT #5). After Sacha's and Pierre's reviews, we asked for
White's Reality Check and a stationary bootstrap. AI suggestions we kept after checking: the R2
benchmark and the minimum-variance mode (AI_AUDIT #6).

---

## #3 - Weekly dataset and data source (Week 1, Sacha Audouy, ChatGPT)

Prompts (verbatim, in French): "si on prend yahoo finance en python au lieu de données bloomberg sur
excel ca passe ou pas ?", then "change par rapport aux commentaire", with the team's comments attached
(weekly data, 8 features, 6 next-week returns, splits by period).

Output: a weekly preprocessing draft. Checked: the Bloomberg export had headers but no numbers
(AI_AUDIT #8); the tests compare each label with raw prices.

Our decision: switch to Yahoo Finance, build the credit indicator from LQD and IEF, and leave the unknown
last label empty instead of zero (a bug the AI found in my daily prototype). What I would write now:
"weekly data, features at the previous session, 6 next-week returns, splits by rebalance date, no label
crossing a split, plus a test of one label against raw prices."

---

## #4 - Week 2 draft and review against Lab 5 (3-4 Dec, Sacha Audouy, ChatGPT)

First draft from our Week 1 archive, then a precise review prompt (verbatim, in French): "Peux-tu
relire notre rendu 2 à partir des consignes du Lab 5 ? [...] le rendement de la semaine du 30 décembre
2016 utilise un prix de janvier 2017. Peux-tu vérifier qu'il est bien exclu du score de validation [...] ?"

Checked: that week is not scored, and the code gives the report's numbers (0.708, 0.698, 1.482).

Our decision: I found the 30 December 2016 leak myself and we removed every label that crosses a split.
The team rewrote part of the draft (entry #5, AI_AUDIT #3, #6, #7).

---

## #5 - My backtest engine on the Week 2 dataset (4 Dec, Pierre Rançon, Claude)

Prompt (verbatim, in French): "remettre TON moteur (walk_forward + estimate(past)) dans src/, branché sur
le nouveau data/processed/weekly_dataset.csv".

This time I wrote the constraints: `past` only holds weeks with `rebalance_date <= signal_date`, 10 bps
on turnover after drift, same grid, R2 against the expanding mean, 8-week block bootstrap, existing
tests must pass. Checked: all tests pass, and changing future returns does not change a forecast.

Our decision: keep my own engine rather than the ChatGPT rewrite. AI suggestions we kept after checking:
a fallback to minimum variance when no portfolio beats cash (AI_AUDIT #7), and robustness checks
(costs, cap, sub-periods, block length) used as checks only, never to choose.

---

## #6 - Notebooks and Week 3 models (9 Dec, Simon Prihnenko, Claude)

Requests (summarized, in French), one step at a time: convert our Week 2 scripts into notebooks in the
format of our labs, with the same numbers (01 to 03); then implement our Week 3 plan, one notebook per
step, each validated before the next (04 k-NN, 05 tree/Lasso/Voting, 06 HMM, 07 ablation); then write
the test notebook (08), check it on validation and run it once after the team review.

Constraints: the template below, the Week 1 grid unchanged, `assert` cells against the Week 2 numbers,
interpretations citing only printed numbers. Output: the code of notebooks 01 to 09, then drafts of the
report and slides. Checked: same dataset and numbers as Week 2, every k-NN neighbour checked for
leakage, 08 on validation gives the Sharpe ratios of 03 to 06; Pierre and Sacha reran 06, 01, 02 and 07
before the test. Three AI mistakes caught (AI_AUDIT #9 to #11).

Our decision: notebooks in our lab format, the grid frozen since Week 1, an ablation rule fixed before
seeing the results, the test run once and only after both reviews, and the k-NN result kept as it is
(1.421 against 1.482, not significant) instead of tuning more on the same weeks.

---

## Prompt template from Week 3 on

```
Schema: one row per week; signal_date < rebalance_date < target_end_date; features known at signal_date.
Leakage: a past week s is usable at t only if target_end_date(s) <= signal_date(t);
  scalers and models fitted on those weeks only.
Checks: Sigma positive definite (Ledoit-Wolf); k <= number of eligible weeks; HMM converged, several
  starts, filtered probabilities. If a check fails: use the 104-week baseline that week and log it.
Tests: every neighbour / training week is eligible; changing future rows does not move mu or Sigma.
Selection: validation 2010-2016 only, fixed grid; test run once at the end.
```
