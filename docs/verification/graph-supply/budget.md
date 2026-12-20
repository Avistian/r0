# Can we afford 50 million accepted tables?

> Earlier experiment. Use [the corrected forecast](decision.md) for
> the current quotas, queue settings and host costs.

**Provisionally yes at $1,250. No at $900 with the measured allocations.**
This is an offline estimate for the two separate TabICLv2-style specialists.
At continuous steady rates the forecast is $957 including the reserve.
Paying a cold refill at every window boundary raises the estimate to $1,141.
A 10% increase in compute time then puts the run at $1,236. A 20% increase
would put it over budget. The [full-width qualification](qualification.md)
still fails the utilization gate. This is not authorization for a scale run.

## What counts

A table must pass admission, reach its assigned head and contribute to an
optimizer update. Each specialist processes only its own inputs. The count
combines classification and regression across all three stages. Repeated
observations, rejected proposals, warmup batches and speculative successes
that never reach training have no value in this count.

The [fixed inventory](inventory.csv) assigns 80%, 14% and 6% of the training
dollars to A, B and C respectively. Hold back 10% of the total for evaluation,
recovery, checkpoints and other overhead. Use the same height distribution
for both task heads and keep the mixture independent of shape. The historical
catalog had 649 Equal-weight slots per 10,000. Here, 650 produce the requested
6.5% in A. The two longer stages are all graph sources, including when a
draw in B or C happens to have fewer than 4,096 rows.

| Stage cap | Tables | Classification | Regression | Estimated new graph fits | Extra draws | Equal-weight |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 49,057,200 | 32,706,438 | 16,350,762 | 36,884,882 | 8,983,600 | 3,188,718 |
| 25,000 | 822,400 | 555,120 | 267,280 | 822,400 | 0 | 0 |
| 60,000 | 120,400 | 81,270 | 39,130 | 120,400 | 0 | 0 |
| **Total** | **50,000,000** | **33,342,828** | **16,657,172** | **37,827,682** | **8,983,600** | **3,188,718** |

The schedule fixes the first three counts and the number of Equal-weight
slots. The split between new graph fits and additional draws uses the
observed reuse rate in the conservative A trial. The actual split remains
unknown until generation. A fresh seed does not prove a mathematically
unique function. There are at most four disjoint draws per accepted graph.
Each passes its own screen. A refusal terminates that fit.

## What the learner actually sees

The [planner](../../../scripts/graph_supply/curriculum.py) addresses a
specific 50M-table schedule, seed 3670001. [Expanding the windows on
CPU](../../../scripts/graph_supply_audit/curriculum.py) checks every planned
slot, head, microbatch, size, page and address range without generating
the 50M datasets. The [schedule digests and exact totals](schedule.csv)
cover 1,671 windows and 461,576 proposed microbatches. Plan checks cannot
certify real admission, GPU memory peaks or recovery on another machine.

| Height cap | Tables above 4,096 | Above 25,000 | Width ≥128 | Width ≥256 | Width 512 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 0 | 0 | 1,364,657 | 582,906 | 1,492 |
| 25,000 | 358,389 | 0 | 23,227 | 10,180 | 17 |
| 60,000 | 63,487 | 21,029 | 3,308 | 1,443 | 4 |

There are 20,412 proposed tables with both at least 2,048 rows and 256
features. Only 1,513 have exactly 512 features. The largest proposed B
and C heights are 24,999 and 59,993. The separate live qualification
exercised the exact cap at each stage. The sizing formula predicts 762,041
table positions in batches below 65 GiB and none above 72 GiB. Integer
batch sizes and partial groups leave space. This forecast assumes small
tables dominate. Increasing wide and long exposure changes the price.
It gives no accuracy assurance for any table size.

## Measurements that set the price

| Phase | Hardware | Delivered | Tables/s | MFU | Input wait | Peak GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A · [seed 36748](https://modal.com/apps/pszar92/r0-367/ap-XXYEmc1FdE27rHjHSwXXYC) | 64 CPUs, 64 GiB, AVX-512 | 40,000 | 125.30 | 8.93% | 0.654% | 70.69 |
| A · [seed 36749](https://modal.com/apps/pszar92/r0-367/ap-Co6UNBfVrOKrPx3GK9fHID) | 64 CPUs, 64 GiB, AVX2 | 40,000 | 125.82 | 8.77% | 0.831% | 70.78 |
| B · [seed 36741](https://modal.com/apps/pszar92/r0-367/ap-1b0wt95qJ6cYLECndlhULV) | 24 CPUs, 48 GiB | 2,400 | 8.04 | 16.47% | 0.210% | 70.62 |
| C · [seed 36741](https://modal.com/apps/pszar92/r0-367/ap-NUXDVaLIUqIF70aPrcswct) | 24 CPUs, 48 GiB | 1,200 | 2.76 | 24.55% | 0.178% | 71.08 |

The last two rows are single live observations. A and B and C used one
A100 80 GB each, at different times. Consult [the raw summary](variable.csv)
and [immutable trial identities](a100-packets.csv). The 80,000 A inputs took
162,813 refusals, plus 920 extra proposals tried speculatively. Every slot
received the earliest acceptance in address order. Buffer peaks reached
5,540 and 8,370 ready tables, with different physical sizes. A 64 GiB host
allocation is separate from accelerator memory. Brief CPU memory spikes can
fall between samples. Summing per-process RSS counts shared pages repeatedly.

## A reproducible estimate

1. Use [Modal's posted rates](https://modal.com/pricing) for one A100
   80 GB at $0.000747/s, plus $0.0000131 per physical CPU core per second
   and $0.00000222 per GiB per second. Charge the full allocation. The
   [platform documents the distinction between requests and limits](https://modal.com/docs/guide/resources).
   The A rate is $0.00172748/s. B and C each cost $0.00116796/s.
   These are planning inputs. No settled invoice was read.
2. Bound each live rate by workers divided by accumulated proposal wall
   time per used table. Include extra attempts and initial prefill work.
   A prefilled queue can make a short learner test look faster than the
   producers. Charge all learner stalls in the measured interval.
3. Compute the expected matrix work of a random table under the [chosen
   distribution](choices.md). Discount the rate if the trial happened to
   be easier. Never give a speed bonus for a difficult sample. The fixed
   schedule calculation additionally charges the more expensive of the
   analytical expectation and the realized plan. Take the slower A result.
4. Reserve six-hour sessions. Start a new one before a window would cross
   that boundary. Charge the greater of 180 seconds and measured overhead
   per start. In the refill scenario additionally charge the measured gap
   between learner interval and worker lifetime at **every** noninitial
   window, even a short final one. Compute time increases apply to the
   work interval. Divide run cost by 0.9 to reserve 10% of the total.
5. Keep table counts in every stage fixed under stress. [The code](../../../scripts/graph_supply_audit/envelope.py)
   produces [the stage costs](cost-stages.csv) and [totals](cost-fixed.csv).
   External storage, non-training jobs and paid downtime beyond the assumed
   gaps would have to fit in the contingency or be priced again.

| Modeled scenario | Base | +5% work time | +10% | +20% |
| --- | ---: | ---: | ---: | ---: |
| Continuous feed | $957 | $1,005 | $1,053 | $1,148 |
| Pay every refill | $1,141 | $1,188 | $1,236 | $1,331 |

The continuous estimate comprises 151.73 active allocation hours across
27 sessions, $861.10 of provisioned run time and $95.68 of contingency.
The refill estimate requires 180.05 active allocation hours over 32 sessions.
Both depend on short real trials. Neither models a complete six-hour
measurement. [Budget capacities](sensitivity.csv) answer the different
question of how many tables fit if each budget is reapportioned by dollars.
At $900 the steady case covers about 47.07 million. The packet rows in that
file repeat the *entire* short worker lifetime and scale setup as well as work.
Keep them separate from the fixed-count calculation.

## Would generation support a faster model?

For each phase, divide target MFU times dense peak by the proposed mean
training FLOPs per table. Compare to the [observed CPU service
bound](cpu-demand.csv), including rejections. The worker count is the
optimistic minimum consistent with strictly less than 5% wait. It assumes
linear scaling and ignores dispatch, transfers and admission variance.

| Stage | Workers used | Maximum estimated supply/s | Demand/s, 30% | Demand/s, 50% | Minimum workers for 30% / 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, slower supply | 61 | 132.93 | 424.26 | 707.10 | 185 / 309 |
| B | 16 | 19.74 | 15.53 | 25.88 | 12 / 20 |
| C | 12 | 10.85 | 3.88 | 6.47 | 5 / 7 |

At current variable-size utilization, the observed wait is low. A much
faster learner could drain the queue in A. Achieving the 30% target
there requires about a threefold reduction in worker service time to
meet the wait bound at 61 workers. B would also need more workers at 50%.
C has mean capacity in both cases. The separate [paced tests at maximum
width](step0f.md) have a lower consumption rate because each table is much
more expensive to train.
