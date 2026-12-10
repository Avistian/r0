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
60 seconds, 32 optimizer updates and 256 datasets. Both phases end on complete stratum cycles.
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
conditions use queues 4/16 and 1/2/4 CPU generation threads, limited by visible CPU
affinity. Numerical libraries use one thread each. Queue capacities count dataset batches and include the current
training batch; larger queues allow future generation during the current update.
Three repeats rotate condition order. All settings remain visible; no pilot
selects a tiny serial workload. Threads measure the current generation backend,
including any Python GIL limitation; this does not benchmark process workers.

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
A conclusion applies only to this workload, trainer, machine and thread backend.
Batch selection is the best measured bounded candidate, not a global optimum.
It does not establish maximum GPU throughput or 100M-task production readiness.

`report.json` contains all supervised attempts, per-setting throughput ranges and
wait fractions. `environment.json` records hardware and source; `plan.json` and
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
  --out /tmp/r0-supply-check --device cpu --seconds 300 --repetitions 3
python3 scripts/audit_supply_packet.py /tmp/r0-supply-check
```

CPU defaults use 0.2-second warmup, two-second measurement and at least 16 updates,
so they cannot satisfy the GPU conclusion gate. The audit checks raw identities,
queue bounds, warmup exclusion, counts and throughput arithmetic independently of
the module's report builder. It does not certify kernel occupancy.
