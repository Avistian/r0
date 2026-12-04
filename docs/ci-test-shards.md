# Full-suite test sharding

The completed serial baseline [run 46238862179](https://github.com/Avistian/r0/actions/runs/46238862179)
spent 8,561 seconds in pytest (7,492 passed, one skipped), out of approximately
8,681 seconds overall. The first ten percent of tests consumed about 78 minutes.

CI runs the whole suite on twelve isolated hosted runners. Static checks and the
existing walkthroughs run in a separate job. No tests, parametrizations,
assertions or socket restrictions are removed.

## Balanced assignment

Every shard collects the complete suite and computes the same assignment.
Whole test files are placed, most expensive first, on the shard with the least
recorded time so far, so module fixtures run once. File costs come from
`scripts/test_shard_durations.json`, recorded from the six-shard
[run 46256404725](https://github.com/Avistian/r0/actions/runs/46256404725) (549 files,
7,930 test-seconds). It keeps the 155 files that took at least ten seconds. Every
other file, including new ones, costs its collected test count times the mean
per-test time of those cheaper files (0.112 s). This keeps the record small
while matching the balance of a full per-file record. A stale record can only
make shards uneven; it cannot drop or repeat a test.

The previous round-robin split over six runners finished its shards between 16
and 27 minutes. With the recorded costs, twelve balanced shards each hold about
11 minutes of tests. The largest file, `tests/explorer/test_causal_session.py`
(about 8.6 minutes), bounds what more shards can gain without splitting files.

## Receipts and the gate

Each shard saves a collection/selection/completion receipt with per-test
durations, JUnit timings and the 30 slowest test durations. The final `checks`
job requires every job to pass and verifies that all shards collected the same
suite, that their selections partition it, and that each shard finished exactly
its selection, so every test ran exactly once. Missing artifacts, collection drift, omissions and
duplicate execution fail the gate. Expected pytest skips keep their semantics; a
shard that receives no files passes with an empty selection.

To refresh the duration record, download a passing run's `test-shard-*`
artifacts into one directory and run:

```sh
python3 scripts/run_check.py python scripts/test_shards.py \
  --record-durations --count 12 --out DIR
```

## Local runs

`make test` and `make check` use the fast regression selection in
`tests/fast-suite.txt`. The full suite remains a separate explicit command and is
still required by CI. A fast-suite pass is not an exhaustive acceptance result.


`make test-all` (and so `make check-all`) runs the same balanced shards as parallel
local processes with one BLAS/OpenMP thread each, then verifies the receipts.
It uses up to eight processes; set `TEST_JOBS=N` to change this. Each process
has its own pytest temporary directory and no pytest cache. A failing shard
prints the end of its log; full logs are under `TEST_OUT` (by default a
per-checkout directory in `/tmp`). `make test-serial` runs plain `pytest`.

To reproduce one CI shard:

```sh
python3 scripts/run_check.py python scripts/test_shards.py \
  --count 12 --index 0 --out /tmp/r0-test-shards
```

Run indices 0 through 11 with the same checkout and output directory, then
verify with `--verify --count 12`.

The fast selection keeps the offline comparison smoke and external predictor
boundary/refusal cases. Two additional full saved-comparison subprocess roundtrips
are exhaustive-only: `test_compare_reports_fixture_gaps_and_quality` and
`test_learner_backend_is_integrated_into_saved_comparison`. Together these took
about 19 seconds in the expanded default suite. Their tests and assertions are
unchanged; `make check-all`, CI shards and plain pytest still run them. The
`comparison-subprocess-budget.txt` fragment affects only the fast command and
leaves generator selection, replay and inspection regression coverage intact.
