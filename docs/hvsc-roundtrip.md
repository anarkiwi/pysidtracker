# HVSC round trip through dejennings

`tools/hvsc_roundtrip.py [--hvsc ROOT] [-n N] [--seed S] [-j J] [--out DIR]` draws `N` tunes
from `ROOT/C64Music` by seed `S`, stratified by the first two directory levels, reads each with
`dis_cli.sid_image` (the dejennings `Image` `pysidtracker dis` gives) and per tune:

- `descend(sid_image(tune))` with every default (header entries, `JMP` slots, banking, resolution,
  pruning), then `roundtrip`;
- `linear(sid_image(tune))` over the load span, then `roundtrip`.

Each tune runs in a worker process under a per-tune limit (`slow` when it is reached); records
go to `DIR/seedS-nN.jsonl` (default `out/hvsc/`, gitignored), one JSON object per tune with
each run's outcome (`ok`, `roundtrip`, `load`, `slow` or the exception and function), time,
instruction count, and descent's unresolved transfers, unreachable sides, overlaps and installed
vectors. A round-trip failure is a dejennings (or `sid_image`) bug to fix, never an exception to allow.

## Results

Seed 1, `-n 500` (499 after stratified rounding), two workers, dejennings 0.1.0:

| Run | Round trips | Median | Slowest |
|---|---|---|---|
| descend | 499/499 | 0.47 s | 60.0 s |
| linear | 499/499 | 0.07 s | 1.5 s |

Descent time above a second is cloudchaymber's `frontier.unreachable` (its `ranges.analyse`):
the slowest tunes take under 0.1 s with `prune=False`. 114 tunes keep 182 unresolved
transfers between them; 1334 branch sides were proven unreachable; 30 tunes install interrupt vectors.
