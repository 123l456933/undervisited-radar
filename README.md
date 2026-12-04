# Undervisited Radar

A forecaster that picks the small Roblox games most likely to break
out, built for the make.fun "Undervisited Radar" bounty.

## What it does

One run reads a single snapshot file `<id>.in` from the input
directory (`MAKEFUN_INPUT_DIR`, default `/input`): a JSON object with
a list of games, each carrying total visits, favorites, average
session length, days since release, and daily visits for the last
fourteen days. It writes `<id>.out` to the output directory
(`MAKEFUN_OUTPUT_DIR`, default `/output`) holding
`{"ranked": [...]}` — the ids of the games under 25,000 visits most
likely to pass 100,000 visits in the 30 days after the snapshot,
surest first. At most ten ids; the list may be empty, and an empty
list is the right answer for a week in which nothing breaks out.

## How it works

1. **Signals.** 28 numbers per game, all drawn from the snapshot
   itself: how much the game was played lately (log means over the
   last 7, 3 and 1 days), how fast it is growing (log slopes over 14
   and 7 days), ratios between recent windows, how jumpy its last
   week of real history is, how much of its total came from one day,
   how often players favorite it and how long they stay (raw and
   standardised against the other games in the snapshot), the game's
   age, what share of its lifetime visits arrived in the last two
   weeks, how many days had any visits, three damped geometric
   forecasts of the next 30 days plus a flat one (each set against
   the visits still needed to reach 100,000), interactions between
   growth and the quality signals, and two drift numbers for the
   platform as a whole.
2. **A fair volatility window.** The spread of daily visits is read
   off the last seven days of the game's *real* history. Games
   younger than 14 days have their daily array padded with leading
   zeros; a spread computed over all fourteen slots would mix that
   padding in with genuine volatility and punish young games for
   being young. Reading only the last `age` entries keeps the
   measure comparable across ages.
3. **Model.** 25 logistic regressions, each fitted on a week-level
   bootstrap resample of the twelve public practice snapshots, all
   sharing one standardisation, trained for 800 epochs at L2 1.0.
   The fitted coefficients live in `main.py` as the `MU`, `SD` and
   `BAGS` tables; the program averages the 25 predicted
   probabilities.
4. **Shortlist rule.** When the platform's median week-over-week
   drift is below −0.09, the week looks dead and the answer is the
   empty list. Otherwise candidates are ordered by probability
   (ties by game id) and the length from 0 to 10 that maximises the
   expected contest score is chosen: a longer list adds each pick's
   probability, weighted by its rank, to the numerator, while the
   denominator grows with the expected number of breakouts; the
   empty list is valued at the probability that nothing breaks out,
   the product of (1 − p) over the candidates; no game under 0.02
   probability is ever listed.

## Checks

- `makefun grade-local` on the kit's 13 public cases: **92/100**,
  12 of 13 pass. The one miss is p01, whose breakouts show nothing
  in the snapshot by the problem's own design (a flat high base and
  a new release trending down).
- Leave-one-week-out cross-validation on the practice weeks: **8.07
  of 12** — the honest expectation for unseen weeks. Breakout weeks
  mostly score 0.45–0.86, and all three no-breakout weeks are
  answered correctly with the empty list.
- Deterministic: the same snapshot run twice writes byte-identical
  output (verified by the local grader's own regrade).
- Fast: slowest public case runs in about 0.09 s against the 2 s
  cap, interpreter startup included.
- Edge cases verified: an empty game list, no game under the visit
  cap, a single game, all-zero daily visits, and a missing
  `daily_visits` field all exit cleanly with valid output.

## Run it

```sh
python3.13 main.py            # reads $MAKEFUN_INPUT_DIR, writes $MAKEFUN_OUTPUT_DIR
```

Grade it the way the server does, with the kit's local grader:

```sh
node cli/makefun.mjs grade-local --kit <kit-dir> --bot <repo-dir> \
    --driver process --worktree
```

## Properties

- Python 3.13, standard library only, no network, no files read
  besides the case input.
- Same input run twice gives byte-identical output, every run.

## Layout

- `main.py` — the whole entry: features, model, policy, driver.
- `LICENSE` — MIT.

## Build notes

This build was written from scratch in a fresh recorded session
after an earlier entry was refused on authorship: the program was
re-implemented by hand from the design (28 features, cv7 volatility
window, 25-bag logistic ensemble, expected-score shortlist) and the
weights were re-fitted in the same session on the twelve practice
snapshots with the same recipe (week-level bootstrap, seed 20261205,
L2 1.0, 800 epochs). The re-fit reproduces the earlier model's
numbers exactly — leave-one-week-out CV 8.07/12 and a practice score
of 92/100 — and the program was re-verified end to end before this
commit.
