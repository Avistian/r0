# Verification of longer training

The [training plan](long-plan.md) and GPU code were committed before
the survey. All 13 reservations used the same archive. Rebuilding
`git archive` over the [22 payload entries](../../../scripts/architecture35/launch.py)
at `67ba7e3a` reproduced the [recorded digests](longer-replay.md#check-input-separation).

## What did we train on?

The same 10,000 synthetic tables contributed a different partition on
each pass. The [training code](../../../scripts/mixture367/training_windows.py)
partitions 3,072 labeled rows into four disjoint groups of 768 and
takes every fourth query from the original 1,024. The first pass uses
window zero on every table, the second uses window one and so on.
Labels for the 256 query rows enter only the loss.

I scanned the FP32 payload independently of the training loader. For
each record I checked the offset in bytes, record length, finite
features and targets, and class bounds. Every classification view
contained all classes in the context. Every regression view had
nonconstant context targets. Each seed addressed all 40,000 records
exactly once, in four successive permutations of the 10,000 tables.

| File | Bytes | Binary | Multiclass | Regression | Median width |
|---|---:|---:|---:|---:|---:|
| Training views | 6,117,769,216 | 13,336 | 13,332 | 13,332 | 29 |
| Independent monitors | 13,447,168 | 32 | 32 | 32 | 16 |

Each update uses four views. A classification and a regression view
in the same update activate both specialists. The counts below come
from the actual inputs, before looking at which models did well.
The [500-update windows](medium/losses.csv) must reproduce them.

| Seed | Updates | Classification | Regression |
|---|---:|---:|---:|
| 36701 | 1–2,500 | 2,462 | 1,994 |
| 36701 | 2,501–5,000 | 2,473 | 1,997 |
| 36701 | 5,001–7,500 | 2,462 | 2,016 |
| 36701 | 7,501–10,000 | 2,476 | 2,051 |
| 36702 | 1–2,500 | 2,462 | 1,984 |
| 36702 | 2,501–5,000 | 2,474 | 2,022 |
| 36702 | 5,001–7,500 | 2,467 | 2,016 |
| 36702 | 7,501–10,000 | 2,477 | 2,036 |

## Checks before and during training

On CPU I saved each medium model after the first real update and
loaded the checkpoint into a fresh optimizer and model. I compared
the second update against the uninterrupted model. The losses, learning
rate, gradient norm and resulting weight fingerprint matched exactly
for all three layouts. The untrained C1 negative control failed the
label check. Its median regression spread was only 0.000505 of the
target spread.

On Modal the workers verified the archive, checked the training
cache and loaded a separate monitor file. Operator traces include
Flash attention and the FP32 Muon optimizer. Each of six jobs
returned a partial checkpoint before its timeout. Each [continuation](medium/attempts.csv)
had the same state digest, opening weight fingerprint, step and
specialist counters as the preceding segment. The state file includes
the optimizer. Five cells switched between A100 PCIe and SXM4.
This checks exact continuity at the handoff. Different GPUs can still
produce different floating-point results on subsequent updates.

| Layout | Seed 36701 last step of first call | Seed 36702 last step of first call |
|---|---:|---:|
| A · Control | 7,121 | 6,957 |
| B · Interleaved | 8,846 | 9,001 |
| C1 · Latent rows | 9,333 | 7,048 |

All 612 state tensors shared with A matched exactly at the start of
each seed. C1 has two additional tensors totaling 1,920 parameters.
The [audit](../../../scripts/architecture35/audit.py) verified every
logged update range, the analytical matrix multiplication count and
the number of specialist updates derived from the two input schedules.
It checked that the saved midpoint belongs to the same sequence and
that every run ends at 10,000. The [training logs](medium/training.csv)
show 9,873 and 9,880 active classifier updates for seeds 36701 and
36702 respectively. Both seeds have 8,058 active regression updates.

The [query isolation check](longer-replay.md#check-interactions-between-query-rows)
found exact agreement for every output of the first query when the
other 255 were zeroed. Removing those rows changed the first output
by at most 0.00000501 in absolute value across [18 cases](medium/isolation.csv).
This check covers one synthetic example per task, seed and architecture.

## Prediction and score checks

Each checkpoint scored 40,837 queries across the 48 development datasets.
Six models and three checkpoints gave 735,066 predictions and 864
model–dataset scores. I checked the [prediction receipts](medium/identities.csv)
and replayed the queries against the private data on CPU. The same
queries recur for paired comparisons. Counting each prediction as an
independent sample would overstate the precision.

I also reduced the anonymous error files independently. The final
differences from A, changes since halfway and paired intervals agreed
with the [decision](medium/decision.json) and [duration](medium/duration.json)
within 1e-12. I checked 24 groups of active specialist counts by
quarter against the input schedule. The [minority decision diagnostic](medium/thresholds.csv)
replayed byte for byte. Additional checks covered either label as the
minority, exact equality to the context threshold, rejection of contexts
with no minority or at least 20% minority share, and missing or duplicate
checkpoint records.

The [offline page](medium/README.md#explore-the-results-offline)
rendered correctly in headless Chromium at 320, 390, 768, 920 and
1,280 pixels. I exercised 288 dataset selections, checked 1,008 values
across task and seed filters, individual datasets and the loss slider,
and compared the 12 recall and false-positive percentages with the
CSV. There were no uncaught errors, external requests or horizontal
page overflow.

## Capacity and training speed

The [capacity survey](medium/hardware.csv) used one random table per
step with 512 predictors and 75% labeled rows on a single A100 80 GB
PCIe. Each entry below gives the mean over the two specialists for
latency and model FLOP utilization (MFU), and the larger of the two
allocation peaks. Each head had three timed calls after warmup.
These are capacity checks. They use more rows and features than
the frozen training views.

| Layout | Rows | Update ms | Predict ms | Train peak GiB | Predict peak GiB | MFU |
|---|---:|---:|---:|---:|---:|---:|
| A | 4,096 | 586 | 140 | 2.50 | 1.39 | 2.22% |
| B | 4,096 | 603 | 147 | 4.08 | 3.27 | 2.15% |
| C1 | 4,096 | 481 | 116 | 2.47 | 1.39 | 1.71% |
| A | 10,240 | 1,335 | 339 | 5.97 | 3.34 | 2.74% |
| B | 10,240 | 1,372 | 355 | 9.95 | 8.05 | 2.67% |
| C1 | 10,240 | 1,069 | 279 | 5.97 | 3.34 | 2.32% |

At the larger shape C1 used about 20% less update time and 18% less
inference time than A. The smaller number of attention pairs reduced
both work and MFU. B used the most memory. Every 10,240 × 512 case
fit comfortably within the 64 GiB limit for the architecture screen.

The [six training runs](medium/training.csv) achieved 16.93–23.97
views/s and 0.60–0.80% MFU. Each training view has 1,024 rows, with
a median of 29 features. The four views in a step are processed in
sequence. The training peaks of 7.75–8.04 GiB include the resident
rank cache. The [FLOP estimate](../../../scripts/architecture35/compute.py)
counts the specified matrix products, triples the forward work for
training and excludes checkpoint recomputation. The denominator
includes cold updates. Neither this run nor the capacity measurement
meets the 30% target. The study does not qualify 25,000 or 60,000
rows, the live generator or a production training budget.

## Cost of this extension

The [separate reservation ledger](medium/attempts.csv) has one survey
and 12 training calls. All returned successfully. The survey reserved
$1.29376056. Each training segment reserved $1.93327056. The total
was **$24.49300728** of the additional $50 cap. The unused portion
is $25.50699272. Adding the previously sealed $364.96679448 gives
$389.45980176 in gross reservations across the related experiments.

| Work | Worker seconds | Estimated USD |
|---|---:|---:|
| Survey | 290.34 | 0.24757 |
| Control, both seeds | 4,817.12 | 4.10746 |
| Interleaving, both seeds | 3,813.89 | 3.25202 |
| Latent rows, both seeds | 3,854.96 | 3.28704 |
| **Total** | **12,776.31** | **10.89410** |

The estimate uses the [same resource rates](costs.md#three-different-dollar-amounts)
as the small screen. It covers the measured worker intervals only.
The reservation includes overhead allowances. I released the temporary
synthetic cache volume after all six terminal states returned. No
generation was purchased and the development evaluations ran locally.

The [billing snapshot](medium/posted.json) covers 07:00 through 09:00 UTC
on 21 December 2026. All 13 applications have matching entries, totaling
**$10.89583921**. This includes the survey. The difference from the
worker estimate is about $0.00174. The temporary cache volume has no
matching line, so its charge is unknown. The [billing report](https://modal.com/docs/sdk/py/latest/Environment#billingreport)
uses completed hours. The last worker returned and the volume was
released before the end of the interval. These amounts are
**NOT_SETTLED**. They exclude later adjustments and charges without
a matching object identifier.

## Repository checks

`make check` passed, including type, import, lint and formatting checks.
The fast suite recorded 6,689 passed, one skipped and six deselected.
I then ran `make smoke` and `make eval-smoke` in order. Seed 3201 passed
the 100-step overfit check. Regression loss fell from 0.20489564 to
0.00779308, binary from 1.01196468 to 0.00004971 and multiclass from
1.79978967 to 0.00007844. The recovery comparison had zero maximum
difference. These are checks of the repository's tiny CPU configuration.

| Smoke task | Metric | Value |
|---|---|---:|
| Regression | RMSE | 1.6096635 |
| Regression | MAE | 1.2452175 |
| Binary | Brier | 0.49116711 |
| Binary | Accuracy | 0.75 |
| Multiclass | Brier | 1.9523922 |
| Multiclass | Accuracy | 0 |

From a clean source export at `1e4d8757` I ran the 124 architecture tests
without a training cache, checkpoints, raw predictions or real data.
All passed. The two architecture decisions replayed. The duration
file and single-file page matched byte for byte. The renderer refused a
modified decision input and an existing destination. The generated
page has SHA-256 `bd5fdd91ec48d5e4d1e4bd82ce88ecbe4946bd0fd66f81d8bfc8d21af16de11e`.

The full suite ran all 11,787 collected cases exactly once across six
shards. There were **11,786 passes and one skip**. The JUnit records
identify the skipped case as the local CUDA variant of
`test_device_is_explicit_and_gpu_agrees_with_cpu`. The A100 training
was a separate experiment. It did not run that test. The additional
[row checks](overlap.md) are separate CPU replays using the published
10,000-step checkpoints.
