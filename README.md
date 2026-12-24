# ADRIFT live forecast log

Written by the [Live forecast workflow](https://github.com/youssef061204/ADRIFT/actions/workflows/live.yml). See it on the [live forecast page](https://youssef061204.github.io/ADRIFT/live.html).

- `forecasts/DATE.json`: the 36-hour forecast published that day, before the scored hours happened.
- `scores/DATE.json`: how it compared with the positions the buoys later reported.
- `ledger.jsonl`: the SHA-256 of every file, with each line also holding the hash of the line before it.
- `summary.json`: totals rebuilt on every run from the files above.

Forecasts and scores are never edited or deleted. To check, run this from the main branch with this branch checked out in `live-log`:

    python -m adrift.live verify live-log
