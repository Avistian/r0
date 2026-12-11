# Can CPU generation keep the GPU trainer fed?

Use `notebooks/supply_colab.ipynb` for the sustained capacity experiment. The older
`task_delivery_colab.ipynb` compares streaming, files and caches; its short pilot
and serial selection cannot establish sustained supply capacity.

## Run on your target GPU

1. Open the published supply notebook in Colab and select a GPU runtime.
2. Run its installation cell; it checks out a full immutable commit.
3. Run the experiment cell once. Installation is outside the 60-minute execution
   allowance. The experiment keeps 10% of that allowance for evidence copying.
4. Run the audit cell. It explicitly prints its exit code and JSON result; expect
   `PASS`. Preserve errors and incomplete attempts rather than rerunning training.
5. Run the Drive cell before disconnecting. It copies and reads back the complete
   packet with hashes and cumulative budget accounting.
6. Run the download cell and share `report.json` plus the printed audit result.

The experiment keeps the existing model, optimizer and eight-stratum shapes.
Each GPU attempt warms up for at least 10 seconds, then measures for at least
60 seconds, 8 optimizer updates and 256 datasets. Both phases end on complete stratum cycles.
A slow case that cannot complete within its reservation stays incomplete.

The model batches compatible dataset shapes/task types in tensor operations;
attention never crosses dataset boundaries. Each optimizer update averages the
losses from its dataset batch. Before comparisons, resident-data calibration tries
batches of 1/8/32/128/256 datasets (CPU walkthrough: 1/4), subject to budget and
conservative memory projections. The fastest measured completed candidate is
frozen for every sustained condition. The pilot itself cannot issue a keeps-up
verdict. A memory/storage limit stops further work; it does not trigger a retry.

The resident reference repeatedly supplies a prepared balanced CPU dataset pool,
without generation or file reads during measurement. It includes the same
host-to-device and trainer overhead as streaming. Streaming generates fresh,
uniquely identified tasks at the same cyclic shapes. Content differs after the
first cycle: this is a throughput comparison, not a learning-quality comparison.

The serial control uses one CPU thread and queue capacity one. Overlapping
conditions compare threads against spawned processes with 1/2/4 CPU workers,
limited by visible CPU affinity and conservative host-memory projections. All
backend comparisons use queue capacity four: the previous hosted run found little
benefit from queue sixteen. Numerical libraries use one thread each. Processes
start without inheriting the trainer's CUDA context and only generate CPU tasks.
Queue capacities count dataset batches and include the current training batch.
Three repeats rotate condition order. All settings remain visible; no pilot
selects a tiny serial workload. Process transport and decoding cost are included
in throughput. Process workers may help or hurt; no speedup is assumed.

## Read the result

| Verdict | Meaning |
| --- | --- |
| `KEEPS_UP` | Even the slowest streaming repeat reaches 95% of the fastest reference; every data-wait fraction is at most 5%, with observed generation/training overlap and measured-window production covering at least 95% of consumption. |
| `SUPPLY_LIMITED` | Even the fastest streaming repeat is below 95% of the slowest reference, and every data-wait fraction exceeds 5%. |
| `INCONCLUSIVE` | Completed sustained samples do not meet either conservative rule. |
| `NO_OVERLAP_CONTROL` | Serial control or no observed generation/training overlap; cannot establish overlapped supply capacity. |
| `INSUFFICIENT_EVIDENCE` | Missing, short, failed or otherwise nonqualifying measurements. |
| `CPU_ONLY` | Local apparatus check, not a GPU conclusion. |

These are descriptive engineering thresholds, not statistical significance tests.
“Generation/training overlap” intersects measured CPU generation wall intervals
with learner update wall intervals. It does not measure CUDA kernel occupancy.
The current learner can leave much of a large GPU idle even when supply keeps up.
A conclusion applies only to this workload, trainer, machine and worker backend.
Batch selection is the best measured bounded candidate, not a global optimum.
It does not establish maximum GPU throughput or 100M-task production readiness.

`report.json` contains all supervised attempts, per-setting throughput ranges,
wait fractions and the profiles below. `profiles.md` presents the same diagnostic
costs as tables, also printed by the run cell.

- Per-generator generation, validation, hashing, serialization and worker CPU
  costs use datasets consumed during measured updates. This includes tasks
  prefetched before measurement. Summed worker durations overlap across workers;
  they are not elapsed campaign time. Parent receive delay includes IPC and
  scheduling. Production coverage counts tasks received by the parent within the
  measured window, so in-transit process results do not mask a supply deficit.
- Pipeline stages separate waiting for futures, deserialization, episode
  preparation, scheduling/logging and learner wall time. Learner wall time
  includes feature preprocessing, device transfer and training; it is not GPU
  busy time.
- A separate resident diagnostic attempt runs a short instrumented sample after
  warmup. Its `python-profile.txt` identifies preprocessing costs;
  `operator-profile.json` summarizes copy operations; `operator-trace.json` is a
  Chrome trace with copy direction and CPU/CUDA events. Copy operators include
  device-local copies too, and inclusive operator totals must not be added.
  Profiler overhead is excluded from sustained comparisons and batch selection,
  but charged to the campaign allowance. A failed diagnostic remains visible and
  prevents the whole campaign from claiming completion.

The audit cell prints and retains `audit-result.json`. Copy the complete packet
to Drive to preserve traces and raw events; the downloaded report alone does not
contain the full trace.

`environment.json` records hardware and source; `plan.json` and
`manifest.json` retain settings and task templates. Each attempt retains
`supply-events.jsonl`, trainer traces, budget, worker log and supervision receipt.
Generation indices and content hashes allow cross-worker/repeat verification.
Steady throughput excludes setup/warmup/teardown; total allocation cost includes
all of them, including failed attempts. Memory/disk caps stop subsequent work.

## Local correctness walkthrough

Use a fresh output directory in the configured checkout:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/supply_benchmark.py \
  --out /tmp/r0-supply-check --device cpu --seconds 600 --repetitions 3
python3 scripts/audit_supply_packet.py /tmp/r0-supply-check
```

CPU defaults use 0.2-second warmup, two-second measurement and at least 16 updates,
so they cannot satisfy the GPU conclusion gate. The audit checks raw identities,
queue bounds, warmup exclusion, counts and throughput arithmetic independently of
the module's report builder. It does not certify kernel occupancy.

## Per-family optimization update

The latest implementation removes repeated scalar metadata introspection,
converts continuous episode buffers in bulk and removes delivery's duplicate
provenance replay. The public producer still validates CPU placement and full
request provenance. Consequently, the report's **Generate** column includes
that required validation, while **Validate** now measures only caller task-index
and training-eligibility checks. Compare combined producer costs across versions;
a smaller Validate column alone is not a generation speedup.

The [family census and remaining costs](verification/issue33-families/README.md)
cover all catalog assemblies at finite shapes, reference routes and the eight
supply strata. They preserve refusals and exact output comparisons. Run the new
pinned notebook on the target GPU to determine whether these CPU changes improve
actual supply; local timing results do not establish that it keeps up.
