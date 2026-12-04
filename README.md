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
holds at most ten ids and may be empty.

## How it works

1. **Features.** 28 numbers per game, all from the snapshot: recent visit
   levels, log-scale growth slopes, week-over-week movement, volatility
   and spike shape, favorites share and session length (raw and as
   within-snapshot z-scores), age, three damped geometric projections of
   the next 30 days measured against the visits still needed, slope /
   quality interactions, and platform-wide drift.
2. **Model.** An ensemble of 25 logistic regressions (week-level
   bootstrap bags over one shared standardisation), fitted on the twelve
   public practice snapshots that ship with the bounty kit. The fitted
   coefficients are embedded in `main.py` as data.
3. **Policy.** If the platform's median drift says the week is dead, the
   answer is the empty list. Otherwise the list length (0–10) is chosen
   to maximise the expected contest score: each candidate length is
   valued by its probability-weighted rank gains over the score
   denominator implied by the expected breakout count, the empty list is
   valued at the probability that nothing breaks out at all, and no game
   below a 0.02 breakout probability is listed.

## Properties

- Python 3.13, standard library only, no network, no files read besides
  the case input.
- Fully deterministic: same snapshot in, same bytes out, every run.
- Fast: a snapshot grades in well under a tenth of the 2-second cap.

## Layout

- `main.py` — the whole entry: features, model, policy, driver.
- `LICENSE` — MIT.
