# Compare synthetic task delivery

[Issue 33](https://github.com/Avistian/r0/issues/33) compares CPU streaming,
precomputed archives and lazy caching while the shared trainer performs real
optimizer updates. The [approved specification](specs/0033-task-delivery.md)
is authoritative. This is a bounded engineering experiment, not evidence that
repeating tasks improves learning or that 100M-task training is ready.

## Run locally

From the configured checkout, use a fresh output directory:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/delivery_benchmark.py \
  --out /tmp/r0-delivery --device cpu --seconds 300 --repetitions 3
```

The local profile uses the tiny learner with eight query rows and all eight
engineering strata at small shapes. It checks the full machinery, including real
training, hashes, cache eviction and model/optimizer recovery. It never makes a
GPU recommendation. Use one repeat for a shorter apparatus walkthrough; fewer
than three repeats cannot select a winning delivery condition.

The harness launches local subprocesses only. It never provisions cloud resources,
starts Modal, downloads datasets, or changes the training default.

## User-started Colab

After the implementation commit is published, generate a notebook pinned to it:

```sh
python3 scripts/build_delivery_notebook.py --revision FULL_IMPLEMENTATION_COMMIT
```

Open `notebooks/task_delivery_colab.ipynb` in a GPU Colab runtime and run it yourself.
It invokes the same `scripts/delivery_benchmark.py` with CUDA, three repeats and a
3,600-second aggregate execution allowance. Package installation is separate.
Limits are 8 GiB host memory, a 75% GPU allocator limit and 5 GiB retained storage.
The supervisor samples the worker process tree and disk usage every 0.1 seconds,
so limit detection has sampling/termination latency. All source work, startup,
failed workers and teardown count toward the recorded allocation time.

The larger fixed learner has 128-context/32-query/32-feature capacity. Eight
strata cover smooth/noisy polynomial regression, periodic binary classification,
three-class prediction, direct forests, a GP hyperprior, categorical observations
and missing observations. These are authored engineering regimes, not paper
mixture weights or exhaustive generator qualification. The pilot selects a bounded
count per stratum; the resulting manifest is frozen before comparisons.

Pilot/tuning, comparisons and recovery have at most 10, 40 and 10 minutes,
respectively. Worker counts 1/2/4 and queue capacities 1/4/16 are attempted where
available. The queue bound includes the current unacknowledged task. Unsupported
settings and exhausted phases are recorded. Aggregate memory/storage exhaustion
stops all subsequent attempts. Recovery has its own phase cap even when earlier
phases finish early. The selected delivery settings are
used consistently across the seven comparison conditions:

- Streaming.
- Saved archives, uncompressed or level-1 DEFLATE.
- Each archive format with a fitting cache or deliberate cache pressure.

Every condition sees the same task order, model initialization and one-task-per-
update schedule. The full four-pass trace supplies cumulative results at 1, 2 and
4 passes. Cold means a fresh application cache, not a flushed operating-system
page cache; newly written precomputed archives can already be in the OS cache.
Native execution does not reorder tasks, so no reordered-stream result is claimed.
This first implementation constructs precomputed archives sequentially and loads
archives on the consumer thread. Worker tuning applies to on-demand generation
(including cache misses). These results describe those implementations; they are
not an optimized asynchronous-I/O ceiling.

## Inspect the evidence

`environment.json` identifies hardware, source revision, configuration and limits.
`manifest.json` identifies every task request. `plan.json` records cache allowances,
condition settings and the selected CPU pipeline. `attempts.json` retains pilot,
comparison and recovery worker outcomes, including startup and failed attempts.

Each comparison folder contains its input/config, raw `events.jsonl`, trainer
traces/checkpoints, archives and receipts, process log, supervisor measurements
and report. A hash binds canonical JSON content and exact tensor bytes, including
diagnostic truth; insignificant JSON whitespace does not change task identity.
Archives additionally have their existing SHA256/CRC completion checks. A valid
archive for a different scheduled request is refused.

The report reconciles proposed/accepted/queued/delivered/consumed tasks and query
targets. Per-stratum rows/features/context/query counts remain visible in the raw
trace. Generation CPU seconds are thread CPU time with one numerical-library
thread; overlapping generation wall durations are work totals, not allocation
wall time. CUDA event spans cover the learner update, not device occupancy. Data
wait is observed at the source boundary. Full allocation timing includes the
measurement overhead.

Matched-workload points include task generation/archive construction and startup.
The equal-allocation comparison counts completed query targets by the shortest
completed comparison's worker-lifetime horizon, using each worker's raw update
timestamps. CPU and GPU seconds are not converted into each other or into money.
Repeat ranges and median seconds per target are reported; a recommendation needs
three completed repeats for every condition and a winning range that does not
overlap competitors. Incomplete packets cannot recommend a winner.

For an independent standard-library audit, run
`python scripts/audit_delivery_packet.py /path/to/packet`. It checks raw event
arithmetic, cross-mode content/order, archive receipts and rollback counts.

For arithmetic review, count `consumed.targets`, compare them with the cumulative
`update.targets`, and divide by supervised allocation seconds. Include rejected
attempt costs. Compare cumulative per-target costs at 1/2/4 passes for the observed
reuse break-even bracket; no crossing between those points is claimed measured.
Inspect `recovery.json` for exact task/content checks, numerical model/optimizer
and prediction agreement (including optimizer scalar settings), RNG/source
progress, a completed update rolled back and replayed, and corrupt/incomplete archive
rejection. The local interruption fixture does not establish a hosted disconnect.

## Retain and restore evidence

Mount Drive in the user-started notebook, then copy to a new destination:

```sh
python scripts/delivery_transfer.py --source /content/r0-delivery/RUN \
  --destination /content/drive/MyDrive/r0-delivery/RUN
```

This copies and reads back the packet with SHA256 checks and records elapsed time
and bytes. It uses only remaining aggregate execution allowance. Failed or
unsettled transfer reservations remain charged; existing destinations are never
overwritten. Keep the source transfer logs alongside the destination receipt. The copied
`budget-custody.json` carries cumulative charges and transfer history across
restoration; an unsettled copy conservatively retains its full reservation.
This measures a mounted-filesystem transfer, not durable provider settlement.

To assess actual Drive/runtime recovery, preserve the complete packet and its
budgets, restore it in a new runtime, verify the copy receipts and run the documented
recovery comparison against the same source revision. Do not silently restart the
whole campaign or reset its allowance. Hosted GPU results, Drive restore behavior,
and cross-session recommendations remain pending until observed there.

## Sustained CPU-to-GPU capacity

To establish whether fresh CPU generation keeps the current GPU trainer fed,
use the [sustained supply experiment](sustained-supply.md) and its separate
`supply_colab.ipynb` notebook. The original delivery comparison above does not
establish that conclusion when its pilot selects a serial queue or tiny corpus.
