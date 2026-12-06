# Undervisited Radar — breakout ranker

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox
Breakout" bounty. `main.py` reads each snapshot in
`MAKEFUN_INPUT_DIR` (default `/input`) and writes `{"ranked": [...]}`
to `MAKEFUN_OUTPUT_DIR` (default `/output`): at most 10 ids of games
under 25,000 visits, likeliest to pass 100,000 visits within 30 days
first. Pure Python 3 standard library, deterministic (no randomness;
probability ties break by game id).

## Model

A single gradient-boosted tree ensemble, fitted offline on the 12
public practice snapshots and shipped as data inside `main.py`:

- 28 features per game: recent 7/3/1-day log daily-visit means, 14d
  and 7d log slopes, week-over-week log ratios, dispersion over the
  last 7 days of real history, single-day spike share, favorites rate
  (raw, log, and in-snapshot z), session length (raw and z), log age,
  last-14d share of total visits, nonzero-day share, three damped
  geometric extrapolations against the log gap to 100k, a flat
  extrapolation, slope x favorites-z and slope x session-z
  interactions, and platform median/aggregate drift.
- Boosting: depth 3, 100 trees, learning rate 0.08, L2 leaf penalty
  1.0, min child 20, logistic loss with Newton leaf values. Features
  are standardized with the fitted mean/sd; all parameters are
  rounded to 5 significant digits (verified not to change any pick).

## List policy

Games are ranked by predicted breakout probability. If the
platform median drift is below -0.09 the week is treated as a dead
week and the answer is empty. Otherwise the list length k in 0..10
maximizes the expected contest score: the numerator accumulates
p_i / log2(i+1) over the chosen prefix (a prefix stops early once
p drops below 0.02), the denominator is the rank-weight sum up to
max(k, round of total probability), and k = 0 is valued at the
probability that nothing breaks out, prod(1 - p_i).

## Validation

Leave-one-week-out cross-validation on the 12 practice snapshots
(checker score summed over the 12 weeks), under two estimators —
a single fit per fold and the 25-bag week-bootstrap family:

- This model: **8.7665** (single) / **9.0260** (bagged protocol)
- Previous bagged logistic regression: 8.0684 / 8.4247

Local grade on the 13 public examples: **96/100** — 12 of 13 pass;
only the brief's example fails (its single eligible game's
probability, 0.108, is too low for the policy to name it, while the
practice weeks pass 12/12). Repeated runs are byte-identical and
the slowest public case runs far inside the 2 s cap.
