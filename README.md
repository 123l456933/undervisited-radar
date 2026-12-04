# Undervisited Radar

An offline program that reads one JSON snapshot of Roblox game records per
case from the input directory (`MAKEFUN_INPUT_DIR`, default `/input`) and
writes a ranked shortlist of game ids — the games under 25,000 total visits
most likely to pass 100,000 visits within the next 30 days — to the matching
file in the output directory (`MAKEFUN_OUTPUT_DIR`, default `/output`).

Run it with Python 3.13, standard library only:

```
python3 main.py
```

How it works, in short: an ensemble of logistic regressions scores every
eligible game from features of its 14-day visit curve (level, momentum,
growth slopes, geometric 30-day projections under several fade rates),
staying-power proxies (favorites share, session length, and their
interaction with growth), curve-shape penalties (spikiness, variance), and
platform-wide drift. The ensemble was fitted on the competition's public
practice snapshots. The shortlist length is chosen to maximise the expected
score under the model's own probabilities, and a snapshot whose whole
platform drifts down hard — the signature of a week where nothing breaks
out — gets an empty list. The full rationale is in the docstring at the top
of `main.py`.

Deterministic: fixed weights, sorted iteration, ties broken by game id.
