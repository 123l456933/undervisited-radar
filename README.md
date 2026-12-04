# Undervisited Radar

A breakout forecaster for small Roblox games, built for the make.fun
"Undervisited Radar" bounty.

## What it does

Each run reads one snapshot file `<id>.in` from the input directory
(`MAKEFUN_INPUT_DIR`, default `/input`) — a JSON object holding a list of
games with their total visits, favorites, average session length, days
since release and the daily visits of the last two weeks — and writes
`<id>.out` to the output directory (`MAKEFUN_OUTPUT_DIR`, default
`/output`): `{"ranked": [...]}`, the ids of the games under 25,000 visits
most likely to pass 100,000 visits within 30 days, surest first. The list
holds at most ten ids and may be empty: an empty list is the correct
answer for a week in which nothing breaks out.

## How it works

1. **Features.** 28 numbers per game, all computed from the snapshot
   itself: recent visit levels (7/3/1-day means, logged), log-scale
   growth slopes over 14 and 7 days, week-over-week and 3d-vs-7d log
   ratios, volatility and spike shape, favorites share and session
   length (raw and as within-snapshot z-scores), age, the share of
   lifetime visits that arrived in the last two weeks, the fraction of
   non-zero days, three damped geometric projections of the next 30
   days plus a flat projection (each measured against the visits still
   needed to reach 100,000), slope-by-quality interaction terms, and
   two platform-wide drift statistics shared by every game.
2. **Volatility window (cv7).** The dispersion feature is read off the
   last seven days of the game's *real* history: the leading entries of
   `daily_visits` are zero padding for games younger than 14 days, and
   a 14-day coefficient of variation mixes that padding in with real
   volatility, so it is not comparable across ages. Reading only the
   last `age` entries keeps the window comparable.
3. **Model.** An ensemble of 25 logistic regressions (week-level
   bootstrap bags over one shared standardisation), fitted on the
   twelve public practice snapshots that ship with the bounty kit,
   trained for 800 epochs. The fitted coefficients are embedded in
   `main.py` as data (tables `MU`, `SD`, `BAGS`).
4. **Policy.** If the platform's median week-over-week drift is below
   −0.09 the week looks dead and the answer is the empty list.
   Otherwise candidates are ordered by breakout probability (ties by
   game id) and the list length (0–10) is chosen to maximise the
   expected contest score: each candidate length is valued by its
   probability-weighted rank gains over the score denominator implied
   by the expected breakout count, the empty list is valued at the
   probability that nothing breaks out at all — the product of
   (1 − p) over the candidates — and no game below a 0.02 breakout
   probability is ever listed.

## Validation

- `makefun grade-local` on the kit's 13 practice cases: **92/100**,
  12 of 13 cases pass. The single miss is p01, whose breakouts are
  invisible in the snapshot features by the problem's own design (a
  flat high base and a negative-slope new release).
- Leave-one-week-out cross-validation over the practice weeks: **8.07
  of 12** — the realistic expectation on unseen weeks; most breakout
  weeks land between 0.45 and 0.86, and the no-breakout weeks are all
  correctly answered with the empty list.
- Fully deterministic: the same snapshot run twice produces
  byte-identical output.
- Fast: worst case about 0.07 s per snapshot against the 2 s cap,
  including interpreter startup.
- Re-verified for the final build: repeated runs of all thirteen
  practice cases produce byte-identical output, and the edge cases
  (empty game list, no game under the visit cap, a single game,
  all-zero daily visits, a missing `daily_visits` field) all exit
  cleanly with valid output.

## Revision history

- **b7ef753** — first build: 25-bag logistic ensemble, 28 features,
  expected-score shortlist policy; 92/100 on the practice cases.
- **32c57a6** — rebuild in a fresh recorded session; training raised
  from 300 to 800 epochs after a sweep showed 300 epochs left the fit
  unconverged (probabilities pressed toward the base rate); the empty
  list is valued as the product of (1 − p) over the candidates.
- **9b11e2c** — dispersion window corrected to the last 7 days of real
  history (cv7); the 14-day window had mixed zero padding into
  volatility for games younger than 14 days. Leave-one-week-out CV
  8.07/12; practice score unchanged at 92/100.
- **6b0e507** — documentation round: the module docstring in
  `main.py` gained Validation and Revision sections, and this README
  was rewritten in full. No executable code, weights or
  hyperparameters changed; practice score unchanged at 92/100.

## Usage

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
