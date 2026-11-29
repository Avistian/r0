# Full-suite CI sharding

The completed serial baseline [run 46238862179](https://github.com/Avistian/r0/actions/runs/46238862179)
spent 8,561 seconds in pytest (7,492 passed, one skipped), out of approximately
8,681 seconds overall. The first ten percent of tests consumed about 78 minutes.
Splitting contiguous folders or blocks would leave strongly unequal jobs.

CI now collects the whole suite on six isolated hosted runners, sorts the complete
pytest node IDs, and assigns every sixth ID to each runner. Parametrized cases
are distributed individually. Static checks and existing walkthroughs run in a
separate job. No tests, parametrizations, assertions or socket restrictions are
removed. Local `make check` still runs the full suite serially.

Each shard saves a collection/selection/completion receipt, JUnit timings, and
the 30 slowest test durations. The final `checks` job requires every job to pass
and verifies that all shards collected the same suite and finished every test
exactly once. Missing artifacts, collection drift, omissions and duplicate
execution fail the gate. Expected pytest skips retain their existing semantics.

To reproduce a shard locally using the existing verification environment:

```sh
python3 scripts/run_check.py python scripts/test_shards.py \
  --count 6 --index 0 --out /tmp/r0-test-shards
```

Run indices zero through five with the same checkout and output directory, then:

```sh
python3 scripts/run_check.py python scripts/test_shards.py \
  --verify --count 6 --out /tmp/r0-test-shards
```

The initial current collection contained 8,103 cases, distributed as three shards
of 1,351 and three of 1,350. These are collection counts, not a claim that the
new full suite has passed. Actual hosted speedup must be measured on the new
workflow. Six shards do not guarantee a sixfold improvement: test costs vary,
module fixtures repeat across processes, and runner availability affects queue
time. No additional dependency or paid runner configuration is introduced.
