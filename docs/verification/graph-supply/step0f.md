# Step 0f • What limits training?

This page covers early measurements. The [final qualification](qualification.md)
uses a later batch schedule and a separate cold-start and recovery test.

The live learner used **9.17%** of the A100's dense BF16 peak across
**1,003.08 seconds** of training. It spent **0.70 seconds** waiting for
the next input, including exposed copies. The input gate passes, but the
30% compute gate fails. Do not start a scale run on the strength of the
supply test.

## How to read the clocks

| Experiment | Which question it answers | Source |
| --- | --- | --- |
| Paced copies | Could one container supply data to a faster model at a specified rate? | [Delivery and waits](transfers.csv) |
| Resident sweep | How fast can these model updates run without a producer? | [Per-step timings](sweep.csv) |
| Live feeder | How fast can we train at full width with both computations running together? | [Stage timings](feeder.csv) |
| Variable sizes | What do variable batches, rejected proposals and optimizer updates cost together? | [Live trials](variable.csv) |

For a measured interval, sum three times each accepted table's forward
matrix-multiply count, then divide by elapsed seconds and
[312 trillion dense BF16 operations per second](https://www.nvidia.com/en-us/data-center/a100/).
The forward count includes projections, attention products, the query
scaling networks and the active prediction head. Checkpoint recomputation,
padding, discarded proposals and synthetic warmup never earn useful FLOPs.
We check the analytical count against the PyTorch operation counter on small
instances. Three times forward estimates forward plus backward. This is
model FLOP utilization (MFU), not an activity percentage from a device monitor.

The producer prepares normalization and labels using the support rows.
A loader thread validates each ready page, stages a pinned CPU copy and
transfers it on a separate CUDA stream. The producer may reuse the page
only after acknowledgment. The learner times from the previous completed
batch through actual readiness. No negative wait is possible if the next
batch arrives early. [The copy implementation](../../../scripts/graph_supply/pinned.py)
also records the full time, including the part hidden behind compute.
The total clock includes compilation that occurs after warmup. Startup,
prefill, teardown and stage transitions are recorded separately.

## Can the producer feed a hypothetical faster learner?

The mixed 4k test uses all 51 source, class and binary balance cells. At
50% demand, the first 1,600-table check spent **38.40%** of its time
waiting. Matching ordinary binary slots to rare responses when a compatible
slot remained improved this to **29.73%**. Up to four disjoint draws per
eligible fitted graph brought it to **8.22%**. Starting expensive work earlier
and allowing workers to refill the last slots reduced the final tail.
The first passing 3,200-table trial used a distance approximation that later
failed a parity test. We removed it. Only the subsequent v7 measurements
count here.

| Height × 512 | Paced MFU | Tables | Target/s | Actual/s | Wait | Total overrun |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 30% | 1,200 | 5.990 | 5.866 | 1.71% | 2.08% |
| 4,096 | 40% | 800 | 7.987 | 7.736 | 2.66% | 3.15% |
| 4,096 | 50% | 3,200 | 9.984 | 9.568 | 3.59% | 4.17% |
| 25,000 | 50% | 128 | 1.264 | 1.242 | 1.65% | 1.74% |
| 60,000 | 50% | 60 | 0.365 | 0.361 | 1.09% | 1.12% |

The tall checks use fresh graphs only. All five trials include real input
copies and let a timer stand in for compute. A nonzero wait makes the
achieved rate lower than the target. For example, the last 4k trial delivered
2,297 distinct fitted graphs plus 695 additional draws and 208 Equal-weight
tables. It recorded 2,906 refusals, 36 unused accepted samples and 57 pending
proposals. No pending or unused proposal contributed to throughput.
The [original CPU tests](delivery.csv) used the earlier unpooled work count
and a looser source inventory. Their lower demand is documented separately.

## What fits in GPU memory?

[The scheduling code](../../../scripts/graph_supply/step_schedule.py)
starts with a regression on 130 measured shapes. For N rows, F features
and B tables the retained-activation estimate in GiB is

```
0.38 + B × (0.00030592 × N + 0.0023992 × F + 0.000017364 × N × F)
```

To reproduce the coefficients, run
`python resident_fit.py shapes.csv` in this directory. The [script](resident_fit.py)
pins the SHA-256 of [all 160 A100 trials](shapes.csv). It retains the
completed shapes where N × F ≤ 2,100,000, matching the retained grid in
[sizes.py](../../../scripts/graph_supply/sizes.py). This leaves 65
classification and 65 regression cases. Ordinary least squares on
`[1, NB, FB, NFB, R, RNB]` separates the row cost and intercept by head,
where R is 1 for regression. Substitute R = 1, then round the intercept,
row, feature and cell coefficients to 2, 8, 7 and 9 decimal places.
The signed errors (estimate minus observed) on those 130 cases span
−0.162 to +0.145 GiB. These are calibration residuals. The long
recomputation path and the six failed allocations are outside this fit.

These coefficients describe one BF16 implementation. They are a starting
point for calibration. They do not predict allocator reservations or the
peak of a different topology. The long-table estimator bounds the largest
column, row and in-context phases separately and trades recomputation for
memory. A failed allocation during calibration is recorded. An actual
training interval cannot drop a batch to finish.

| Rows | Features | Microbatch | First measured peak GiB | Activation policy |
| ---: | ---: | ---: | ---: | --- |
| 257 | 19 | 338 | 71.71 | retain |
| 1,024 | 64 | 44 | 71.85 | retain |
| 1,531 | 117 | 18 | 70.67 | retain |
| 4,096 | 256 | 3 | 61.44 | retain |
| 4,096 | 512 | 1 | 40.58 | retain |
| 10,240 | 512 | 2 | 68.81 | recompute |
| 25,000 | 512 | 2 | 68.56 | recompute |
| 60,000 | 512 | 2 | 67.98 | recompute |

The 65–72 GiB band is a target. Integer microbatch sizes and different
lifetimes mean some shapes underfill. A [separate two-table 4k trial](checkpoint-pair.csv)
checkpointed just the first column layer and used 66.79 GiB. Classifier
prediction and gradient relative differences were 0.00323 and 0.00272
against processing each table alone. It achieved 8.47% MFU. More occupancy
alone did not solve utilization. Earlier [batch-size trials](batch-size.csv)
include the out-of-memory results.

## What did a real update cost?

The [resident A100 sweep](https://modal.com/apps/pszar92/r0-367/ap-wJdHEdOSGGNuokiS0w6aSF)
completed 26 microbatches, 1,234 synthetic tables and 129.86 seconds of
timed work. It averaged **11.31% MFU** with a maximum peak of 71.85 GiB.
A narrow 52,717 × 11 batch reached 36.26%. Full-width results were much
lower. The [live A100 job](https://modal.com/apps/pszar92/r0-367/ap-10K9YLuUmL9cF5SqZ9ubRo)
kept both task specialists resident and used up to 21 producer workers
within one 24-core allocation.

| Stage | Tables | Optimizer updates | Training s | Tables/s | Wait | MFU | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 4,096 | 400 | 26 | 254.76 | 1.570 | 0.043% | 7.86% | 40.18 |
| B · 25,000 | 78 | 11 | 382.75 | 0.204 | 0.041% | 8.06% | 68.34 |
| C · 60,000 | 30 | 4 | 365.58 | 0.082 | 0.119% | 11.24% | 67.81 |

The 508 tables comprised 400 distinct fitted graphs, 82 additional draws
and 26 Equal-weight tables. All 558 refusals and 15 unused admissions remain
in the receipts. These are engineering exposures. The synthetic timing
jobs neither train a production checkpoint nor qualify an accuracy gate.

The measured worker times of 229.82 and 1,081.57 seconds imply about **$1.48**
combined at [Modal's posted rates](https://modal.com/pricing) for the GPU
and requested CPU and RAM. Their conservative upfront reservations were
$1.5123 and $1.9575. Worker time omits provider-side startup and shutdown.
Neither estimate is a settled bill.

## Which optimizations were active?

The step harness compiles the repeated full row blocks with
[full-graph compilation](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html),
uses [fused AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html)
with FP32 master parameters and forces
[Flash SDPA](https://docs.pytorch.org/docs/2.15/generated/torch.nn.attention.sdpa_kernel.html).
Warmup checks forward and backward dispatch records and the fused optimizer
operation. The harness stops if these are absent. It keeps both the actual
mean loss and the pre-clip gradient norm on optimizer updates.
[BF16 grid comparisons](precision.csv) on both tasks and three heights
improved speed by 11.8–14.9% against the previous grid. Their largest
relative prediction and gradient differences were 0.00949 and 0.00852.
This is a numerical check on those inputs. It does not show convergence.

The [isolated Flash timings](sdpa.csv) explain why tuning the input queue
alone cannot get to 30%. At 4,096 × 512 the current attention calls alone
take about 236 ms for one forward and backward pass. The entire table has
a 167 ms budget at 30%. Two full row attention layers account for 129 ms.
This is a measured constraint of these kernels on that host. Faster kernels
or a cheaper architecture could change it.
