# G6 · CPU producer sizing for #367

[Checkpoint shape matching](shapes/README.md) measures potential E2 substitutions against native.

[Full S1 schedules and CPU packing](final/README.md) supersede the preliminary
worker estimates below for the five mixed-width arms.

**HOLD for the full catalog.** None of the six sizes admitted every
requested family in either census. In the original width census at
4,096 × 512 the 30 production successes alone imply about 0.72 tables/s
with 16 producers under the contention scenario below. A learner taking
three tables/s would drain the queue. Increasing prefetch cannot cover
this gap over a long run. For the actual five-arm pilot, keep complete
offline preparation and measure the ready-file reader against the timed
learner before choosing a production worker count.

This [offline model](../../../../scripts/mixture367/producer_sizing.py)
uses `producer-sizing-367-v1`. It changes no prior, publishes no training
inventory and submits no jobs. The scaling projections are scenarios. Target GPU
throughput, host memory, live queue stability and current billing are
**NOT MEASURED**.

## What was measured

[The #33 training packet](../../issue33/production/README.md) measured
three repeats per worker count, using batch four and 22 timed updates
after warmup. These [recomputed medians](demo/historical.csv) describe
two historical packets on their own workloads. Waiting is the fraction
of timed training spent waiting for input.

| Producers | Ordered tables/s | Ordered wait | Ready-first tables/s | Ready-first wait |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.186 | 79.21% | — | — |
| 2 | 0.375 | 63.73% | — | — |
| 4 | 0.696 | 36.27% | — | — |
| 8 | 0.905 | 20.10% | 1.055 | 1.73% |
| 16 | 0.981 | 5.90% | 0.946 | 1.18% |

Eight ready-first workers consumed fastest in the second packet, but
that run started timing with 14 ready inputs and published only 0.887/s
during measurement. The 16-worker case had 47 ready inputs. Short-run
consumption can therefore exceed sustained supply. The two ready-first
medians stay separate from the ordered sensitivity curve.

The [catalog observations](demo/observations.csv) come from one CPU
regression draw per family, size and limit profile at 50% context. This
is a stress panel. The five 75%-context Stage 1 arms each have their own
widths, refusal rates, reservations and preparation costs. Their capacity
cannot be inferred from these catalog counts. `cold_yield` divides
successful tables by summed process seconds including startup, refusals
and timeouts. `warm_rate` divides successes by summed generation and
validation seconds on completed tables alone. Neither measures concurrent
production. The report lists each unavailable family and status.

## Modeled sensitivity

The following rows use 16 workers under production limits. The partial
rates and upfront requirements illustrate the successful subset only.
Whenever a requested family failed, every mode is marked unavailable.
No failure is retried and no faster family takes its place.

| Rows × features | Completed / 48 | Warm 1/s | Live 16/s | Buffered prefill | Full disk GiB | Full prep h |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [4,096 × 256](demo/4096x256.csv) | 36 | 0.318 | 1.342 | 5,536 | 94.1 | 0.55 |
| [4,096 × 512](demo/4096x512.csv) | 30 | 0.170 | 0.719 | 7,612 | 183.2 | 1.02 |
| [10,240 × 512](demo/10240x512.csv) | 27 | 0.129 | 0.545 | 8,192 | 454.2 | 1.35 |
| [25,000 × 512](demo/25000x512.csv) | 22 | 0.112 | 0.472 | 8,436 | 1,105.2 | 1.55 |
| [60,000 × 256](demo/60000x256.csv) | 12 | 0.223 | 0.941 | 6,872 | 1,360.3 | 1.51 |
| [60,000 × 512](demo/60000x512.csv) | 10 | 0.372 | 1.572 | 6,864 | 2,649.0 | 2.94 |

A higher apparent rate at 60,000 rows reflects a changed set of surviving
families. The 60,000 × 512 scenario also exceeds the assumed reader and
disk capacities. Its prefill alone would require 1,818 GiB.

## Assumptions and limits

[Scenario inputs and output hashes](demo/scenario.json) identify this
example. The linked CSVs include both profiles at all five worker counts.

- Workload is 10,000 tables in batches of four. Three tables/s is a
  hypothetical demand from the #367 probe threshold. It is not a GPU
  result. `ideal_s` is linear scaling of warm throughput. `concurrent_s`
  scales warm throughput by the historical ordered consumption ratio to
  one worker, capped at worker count, then multiplies by 0.8. The ratio
  includes learner bottlenecks and the extra 20% derating is an assumption.
- The [public planner](../../../issue33-production-supply.md)
  compares live supply, finite buffering and full preparation. At demand
  D and buffered rate P the starting inventory covers the larger of one
  batch and `10,000 − P × (10,000 − 4) / D`, plus two seconds of demand,
  rounded up to whole batches and capped at the segment length. Buffered
  publication is limited to 256 MiB/s writes. Full preparation uses
  ideal scaling capped by this same writer. File reading and decoding
  are assumed to reach 320 MiB/s. Simultaneous reads and writes must
  be qualified on the intended filesystem.
- [Compact transport](../../../../src/r0/modules/delivery/lib/compact_codec.py)
  stores an eight-byte value and a one-byte tag per cell. Assume 128 bytes
  per row, 512 bytes per feature and 8,192 bytes more per task for metadata
  and file overhead. This is a storage scenario, not an upper bound on
  arbitrary strings. Reader prefetch reserves two batches plus a separate
  active batch. Worker memory uses the largest observed process RSS
  including refused attempts times worker count. This sums shared pages
  repeatedly and can miss unobserved peaks. Full preparation separates
  worker and reader phases. The modeled allowances are 64 GiB host and
  512 GiB disk, after reserving other resources. Allow separately for
  staging, OS, learner, pinned copies, logs and retained checkpoints.
- Costs use #33's frozen USD 3.312/CPU allocation hour, 6.0012/GPU
  allocation hour and 0.000125/GiB-hour. Concurrent CPU is assumed bundled
  with the GPU. Startup, transfer, retries, rejection overhead in the warm
  estimate and ancillary charges are omitted. These are sensitivity
  figures even where a mode is infeasible. They cannot establish D2
  compliance or authorize spending.

## Reproduce or update

From the repository root in the existing Python environment, set
`CENSUS` to the width census directory
`docs/verification/issue367/generator-width/results`. The pinned hash
identifies its `SHA256SUMS`. Use a fresh output directory.

```bash
OUT=$(mktemp -d)
PYTHONPATH=src python scripts/mixture367/producer_sizing.py \
  --census "$CENSUS" \
  --sha256 2ef47b5d9353262e2bb9a6fb8332b44388f1003d9e453a34d13cc21bd1ba8881 \
  --out "$OUT/replay"
diff -r docs/verification/issue367/producer-sizing/demo "$OUT/replay"
PYTHONPATH=src python -m pytest tests/workflows/test_producer_sizing.py
```

For later versions use the corresponding six-size results directory
and its reviewed manifest hash. Only the six named paired CSVs are read
from that manifest. Use `--family` once per predeclared family to model
a separate equal-weight workload. The default requests all 48. Pass
`--settings` a JSON object overriding any fields in `assumptions`. Review
mode-specific `*_ok` and `*_reasons` columns before interpreting any rate.
No scenario replaces a matched family, CPU and learner measurement.

## Does preparation keep up for each arm?

Use each arm's own signed-off S1 assembly receipt and its own consumer rate.
A 200-update probe on a different arm supplies a scenario only. For a live
comparison measure the learner's demand with a full queue, keeping the
batch size and shapes fixed. Dividing consumption by elapsed time while
the queue is empty understates the rate needed to avoid stalls.

```bash
python scripts/mixture367/producer_sizing.py \
  --published "$ARM/published.json" --sha256 "$RECEIPT_SHA256" \
  --tables-s "$DEMAND" --out "$ARM-supply.json"
```

Repeat for native, History, Revised split, Nine-wide and equal-weight.
The receipt pin is the SHA-256 of published.json from a verified assembly.
Use 3 tables/s as a planning scenario until per-arm demand is available.
A HOLD receipt reports the observed work but gives no capacity verdict.

The model assigns whole blocks in order to the next free worker at 1, 2,
4, 8 and 16 processes. It sums all proposal, rejection and selection time
within each block and adds assembly once after the last block. Only 10,000
scheduled tables count toward supply. Surplus still costs preparation time.
Worker seconds are elapsed block times, not CPU utilization. Reusing these
durations assumes unchanged contention. The model omits worker startup,
transfer and extra storage contention. Do not treat it as a measured
scaling curve or as evidence that 16 workers fit a particular host.

For a hypothetical continuous stream at the modeled rate, the buffer
estimate covers the largest cumulative shortfall at batch starts. Batch
one needs four tables at time zero. Batch 2,500 needs all 10,000 after
9,996 divided by demand seconds. Bursts, late blocks and variance can
increase this requirement. **The actual pilot requires all 10,000 up front**
because selection and the schedule digest depend on the complete pool.

A reader benchmark with an already prepared pool tests delivery only.
To verify live generation, time concurrent preparation and consumption
for each recipe on the intended host and record inventory completion
times, published tables, queue depth, starvation time, peak RSS and disk,
and acknowledged tables per second. Compare against the same learner
fed from a full queue. Report live supply as NOT MEASURED until that run.

### How many CPU workers?

The `cpu_requirement` object models repeated 10,000-table pools. At 3
tables/s the next pool must be ready within 3,333.33 seconds. This is a
planning input. Supply a measured consumption rate per arm when available.

- `ideal_lower_bound` divides total worker seconds by the available time
  after serial assembly and rounds up. It ignores indivisible work.
- `minimum_workers` checks every integer from one to the number of blocks
  in that arm. Each job runs on one single-thread CPU worker. Start the
  next block on the earliest available worker in frozen plan order.
- `minimum_workers_20pct_spare` reserves 20% of the deadline for variation,
  including contention. This sensitivity case is an assumption. A null
  count means no tested count meets the target. An individual slow block
  or serial assembly can determine the limit regardless of worker count.

These are preparation workers only. Allow additional capacity for the
reader, transfers and host work. The pilot itself consumes immutable
precomputed files and needs no live generation workers during training.

## Updated catalog model through G5

The [G5 scenario](g5/scenario.json) pins the cumulative census manifest.
At [4,096 × 512](g5/4096x512.csv), 36 families succeeded at production
limits. The remaining 11 refusals and one timeout keep the full catalog
on HOLD. With 16 workers the successful subset models 3.28 tables/s at
ideal scaling and 0.87 tables/s with the historical contention proxy.
At 3 tables/s the buffered scenario needs 7,124 upfront tables.
These scenarios have different family weights and resource policies from
the five pilot recipes. Use the per-arm schedule reports for pilot sizing.
The G6 sizing tool changes no generator and reuses the G5 worker records.

## Fixed requested widths

The [stress script](../../../../scripts/mixture367/arm_width.py) requests
4,096 × 256 or 4,096 × 512 without changing a pilot block. Use the pilot
preparer checkout, its pinned local dependencies and the same verified
upstream source. Point `PILOT` at that checkout and `SIZING` at this one.

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PILOT/src:$PILOT/scripts/mixture367:$PILOT/scripts/mixture366:$PYTHONPATH"
python "$SIZING/scripts/mixture367/arm_width.py" \
  --receipt "$BLOCK/receipt.json" --sha256 "$BLOCK_SHA256" \
  --upstream "$UP" --width 256 --out "$OUT"
```

The sample includes all 48 equal-weight families once. Other arms take
48 addresses in SHA-256 order from the original proposals, including
refusals. Both widths reuse the same addresses, routed families and
operations. The script re-evaluates the signal when used, generates
fresh tables, checks context quality and writes accepted episodes to
temporary storage. It skips inventory-wide reranking and final assembly.
No stress draw is eligible for training. In particular these timings
do not establish the rate for a new fixed-width training mixture.

The sampler may emit fewer active features than requested. Count accepted
narrower tables separately. Divide exact-width accepted tables by total
draw seconds including refusals and narrow outcomes. Import and archive
verification time is excluded. The process runs on a shared CPU host.
The equal-weight path uses the original pilot task version. Its 512-column
refusals are expected even when an upgraded catalog version can succeed.

## First observations from all five arms

The [frozen draw plan](initial/plan.json) covers 87,840 proposals. The
[first nine block receipts](initial/) capture concurrent single-thread
jobs on a shared host. For this early estimate repeat the observed mean
block time for all planned inventories of that arm, charge every planned
draw and assume zero assembly time. Divide 10,000 scheduled tables by
the resulting time. Selection counts here precede final surplus removal.

| Arm | Observed blocks | Selected | Mean seconds per block | Ideal minimum | Whole-block minimum | With 20% spare time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native | 4 | 3,904 | 1,277.6 | 6 | 7 | 7 |
| History | 1 | 1,008 | 3,087.4 | 10 | 10 | Infeasible |
| Revised split | 1 | 1,008 | 1,397.6 | 5 | 5 | 10 |
| Nine-wide | 1 | 1,008 | 1,449.7 | 5 | 5 | 10 |
| Equal-weight | 2 | 1,501 | 2,519.4 | 16 | 20 | 20 |

The target is 3 tables/s on each arm separately. History has about 246
seconds left before the deadline even with all ten blocks in parallel.
The equal-weight control needs all 20 workers because a second wave takes
too long. A 20-worker run has not been measured. Final assembly, slower
blocks, contention and shortages can invalidate these estimates. Recompute
from each complete verified assembly as described above before choosing a
host. Use offline preparation for the actual pilot.

### Results by arm and requested shape

Each row covers 48 attempts. The worker column divides 3 tables/s by exact-width yield and rounds up under perfect scaling. These are sensitivity estimates for independent stress draws. They omit inventory assembly and assume no contention. They do not size the mixed-width pilot.

| Arm and requested columns | Exact | Narrow | Refused | Seconds | Exact/s | Ideal workers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [equal-weight 256](stress/equal-weight-256/draws.jsonl) | 13 | 0 | 35 | 353.5 | 0.0368 | 82 |
| [equal-weight 512](stress/equal-weight-512/draws.jsonl) | 0 | 0 | 48 | 0.2 | 0.0000 | No yield |
| [history 256](stress/history-256/draws.jsonl) | 19 | 28 | 1 | 200.1 | 0.0950 | 32 |
| [history 512](stress/history-512/draws.jsonl) | 21 | 26 | 1 | 361.9 | 0.0580 | 52 |
| [native 256](stress/native-256/draws.jsonl) | 22 | 17 | 9 | 196.6 | 0.1119 | 27 |
| [native 512](stress/native-512/draws.jsonl) | 13 | 20 | 15 | 365.5 | 0.0356 | 85 |
| [nine-wide 256](stress/nine-wide-256/draws.jsonl) | 24 | 20 | 4 | 219.3 | 0.1094 | 28 |
| [nine-wide 512](stress/nine-wide-512/draws.jsonl) | 21 | 23 | 4 | 514.4 | 0.0408 | 74 |
| [revised-split 256](stress/revised-split-256/draws.jsonl) | 24 | 20 | 4 | 198.9 | 0.1207 | 25 |
| [revised-split 512](stress/revised-split-512/draws.jsonl) | 21 | 23 | 4 | 536.2 | 0.0392 | 77 |
