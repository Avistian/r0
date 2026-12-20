# Do taller Stage A tables solve the throughput problem?

## The table count hides a distribution choice

The [proposed compact inventory](schedule-masked.csv) contains
49,057,200 Stage A tables. Of those, 2,291,043 (4.67%) reach 1,024
rows and 1,477 have 512 columns. The schedule tests a large number of
**variable-size** supervised tasks. Even with the full-width
qualification, this would be a different training experience from
always seeing 1,024–4,096 rows. There is no predictive-quality result
that would justify choosing the compact distribution for cost alone.

The following [calculation](height_cost.py) keeps the Stage A width
law, task share, two paper-sized specialists and total table count
fixed. It integrates over the integer-valued row and column
distributions. The underlying [table work](../../../scripts/graph_supply/size_law.py)
is forward matmul work times three. This is a per-table approximation.
For the compact law the planned batches give 220.49 GFLOP per table
and the approximation gives 220.75.

| [Stage A heights](height-cost.csv) | Mean rows | Mean width | GFLOP per table | Tables/s at 30% | Tables/s at 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Compact, C128M6 | 577 | 29.0 | 221 | 424.0 | 706.7 |
| Log-uniform 512–4,096 | 1,724 | 29.0 | 768 | 121.8 | 203.0 |
| Log-uniform 1,024–4,096 | 2,216 | 29.0 | 1,016 | 92.1 | 153.5 |

The 30% and 50% columns are required consumption rates on one dense
BF16 A100. Increasing table height reduces required task throughput
at equal utilization. It also raises total work for a fixed 50M tasks.

## Hold only the learner clock fixed

Use 56 / 24 / 24 physical CPU cores and 48 GiB per stage. Include
the [whole-worker B and C allowance](resources.md) of $214.03.
Keep 10% of the total for contingency, including on A. Charge no
additional Stage A setup, waiting, refill or shutdown beyond the
specified effective MFU. This optimistic comparison isolates the
change in useful work. It assumes infinite supply at each target.

| Stage A heights | At the short trial's 8.49% | At 30% | At 50% |
| --- | ---: | ---: | ---: |
| Compact | $935 | $418 | $336 |
| Log-uniform 512–4,096 | $2,723 | $924 | $640 |
| Log-uniform 1,024–4,096 | $3,533 | $1,154 | $778 |

None of these cells is a forecast of the full campaign. The actual
short trial had different total FLOPs per table. Its utilization cannot
be assumed to transfer to taller shapes. The [queue estimates](queues.md)
also include generation, replenishment and timing variability.

## Check the supply assumptions

In the [early 120k sample](earlier-height-supply.csv), 5,097 tasks
happened to have 1,024 or more rows. At the observed class and width
mix those tasks alone would require 86.49 tables/s at 30% MFU. A
projection to 61 workers gave 122.69 tables/s before addressing
variance. This subset has a different height law and contains zero
512-wide positions. It cannot certify performance on a new distribution.

I therefore declared a [separate inventory](high-plan.csv) before
timing the CPU workers. The [test](high_stage.py) changes only the
height distribution during shape assignment. It keeps C128M6
observation requests, the additional support screen and the same
source, class and typed-binary quotas. B and C do not change. These
30,000 positions use three diagnostic windows and new shape identities.
Their address allocations start at 220,000, 230,000 and 240,000 in
the campaign address space. The same ranges also appear in the proposed
50M schedule and the unlaunched masked A100 probe. They are training-side
checks. They do not form a holdout or add to the 50M training tables.

- 814 ordered batches, 20,001 classification tasks, 10,002 binary,
  5,040 typed minority slots and 1,950 Equal-weight slots.
- Mean height 2,177.66, mean width 28.56, 990.25 GFLOP per table.
  Largest sampled width 512 and largest height 4,086. The maxima
  need not occur in the same table.
- The [mean-capacity check](service_limits.py) uses the planned work
  for compact tables and the integrated work for the taller
  alternative. The queue replay instead uses the actual work in
  each finite sample. Its 30% and 50% targets specify learner speeds
  while data is available. Input stalls lower end-to-end MFU.

## Intermediate range

I also declared a [512–4,096 alternative](middle-plan.csv) before
running either new CPU test. This changes one bound of the height law.
The same three window seeds and addresses now give 645 batches, mean
height 1,706.51, mean width 28.32 and 756.60 GFLOP per table. These
30,000 positions have the same counts for source, classification, binary
and minority quotas as the taller sample. The high and intermediate
tests are alternative views of those positions. Counting both as 60,000
independent training examples would be incorrect.

The declaration records the seed, offset, counts, dimensions, useful
work and ordered shape digest. I checked that explicitly requesting a
1,024-row minimum reproduced the first declaration and that reading one
height law under the other declaration failed in both directions.

## Check warm time against the live shapes

The [timing calculation](height_clock.py) fits the group-duration model
from [the queue study](queues.md) on two A100 runs and predicts the
third, rotating the held-out run. It excludes the first five groups
per run before fitting and scoring. Predictions include training time
while input is available. The [complete error table](tall-warm-errors.csv)
uses **nested** cuts. For example, all groups with at least 3,072 rows
are also counted in the 1,024-row band.

| Minimum rows | Held-out groups across three runs | Range of total timing error by run | Largest absolute-error sum divided by seconds |
| ---: | ---: | ---: | ---: |
| 512 | 487 | +0.78% to +2.44% | 3.08% |
| 1,024 | 114 | +0.44% to +2.85% | 4.16% |
| 2,048 | 72 | −0.50% to +2.51% | 4.72% |
| 3,072 | 37 | −1.10% to +1.54% | 5.64% |

Fitting all three trials, I applied the estimate to each of the declared
groups in the two 30k inventories. Keep 56 cores and 48 GiB in A. Retain
$214.03 for B and C as in the earlier exercise and the 10% reserve.
Assume free Stage A startup, refills, stalls and shutdown. The minimum
effective Stage A rate is 83.51 tables/s at $1,250 or 126.12 at $900.

| [Estimated Stage A clock](tall-warm-projection.csv) | Warm seconds per 30k | Tables/s | Warm MFU | Total for 50M |
| --- | ---: | ---: | ---: | ---: |
| Log-uniform 512–4,096 | 664.17 | 45.17 | 10.95% | $2,129 |
| Log-uniform 1,024–4,096 | 844.85 | 35.51 | 11.27% | $2,650 |

Neither alternative fits $1,250 under these assumptions. They need about
1.85× and 2.35× as many tables per second, respectively, even before
Stage A overhead. A higher MFU estimate can accompany a lower table rate
because the model processes many more tokens per task. The held-out errors
are checks on historical subsets. They are not confidence limits for an
entirely different distribution, nor evidence of its predictive value.

## Is the producer still the limit on the taller subset?

In the [120,000 screened deliveries](screened-height-supply.csv), the
5,097 with at least 1,024 rows required a mean 1,082 GFLOPs. At a 30%
active MFU that is 86.49 tables/s. The calibrated estimate with 61
producers is 99.18/s. These are averages on a subset. At 50% the same
estimate has a 31.2% sustained wait floor even with perfect dispatch.
Among the 66,628 shorter than 512 rows, the average cost was just
118 GFLOPs, so even 30% would consume 793.92/s against 144.78/s of
estimated production. Such a stream would spend at least 81.76% of
the time waiting. The short examples dominate the table count, while
the taller examples dominate some of the arithmetic.

The forecast uses the actual variable-shape proportions of each subset
and includes all attempted work for its slots. No 512-column table
appeared among these 120,000. The separate [full-width qualification](qualification.md)
is needed. No independent feeder trial is implied by slicing a trace.

## A direct test with a 1,024-row minimum

To check the effect of taller inputs I generated three independently
addressed 10,000-table windows, with [the plan fixed first](high-plan.csv).
The sampler changes only the Stage A height law. Widths, the specialist
split, role quotas, masking and support screening follow the compact
candidate. The [30,000 real CPU deliveries](height-cpu-supply.csv)
include 22,511 fresh fitted graphs, 5,539 further disjoint draws and
1,950 Equal-weight tables. All 39,563 refused proposals and 746 overflow
grants were charged. No surplus was delivered. Five workers on the local
host took 5,391 seconds, reaching a sampled process-group peak of
2.89 GiB PSS. Timing includes shared machine load.

[Replaying the queue](high-service.csv) with the calibrated A100 host
cost gives about 18,159 worker seconds. At 30% active MFU the learner
would request 94.52 tables/s. With 60 cores the projected wait is 2.37%.
At 64 cores the projected mean supply is 100.78 tables/s and the
projected wait including dispatch is 1.00%. Twenty percent longer
service drops supply to 83.98 and increases wait to 12.04%. At 50%
active MFU the same two 64-core scenarios miss with 36.67% and 47.22%
wait. The replay uses the declared height law and the measured cost
of all proposals. No A100 ran this experiment.

This illustrates a tradeoff. More work per table gives the CPU longer
to prepare each next input, but the GPU must still pay for that work.
The budget comparison above rules out imposing this minimum on the
entire stage at today's measured learner speed.
