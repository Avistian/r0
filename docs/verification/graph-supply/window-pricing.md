# Budgeting for difficult windows

> Earlier experiment. Use [the corrected forecast](decision.md) for
> the current quotas, queue settings and host costs.

**Estimate only.** A 50M run is plausible within $1,250 at the measured
order of throughput. There is little room for a combination of slower
training and longer refills. The current compute gate has failed.
Do not start training from this forecast.

## Why this differs from the earlier estimate

The [earlier calculator](windows.md) compares each stage's average
useful work with a timed A100 sample. That gives about $1,099 at the
measured rates with the measured allocations and one refill per
window. The alternative below charges for individual windows that
cost more without expecting a refund for those that cost less. It
keeps all 50 million slots. The 10% reserve is already included.

The [revised schedule](schedule-masked.csv) has 1,227 Stage A windows,
343 Stage B windows and 101 Stage C windows. These are engineering
allocations. They have not been selected for predictive quality. The
[Stage A timing](linked-summary.csv) covers the earlier C128 policy on
56 CPU cores with 53 producers, including a handoff from 10,000 to
2,000 tables. The [long25 and long60 trials](variable.csv) measure
B and C with 24 cores. Each measurement used one A100 80 GB on Modal.
The new C128M6 policy and the lower Stage A allocation have no live
A100 measurement.

1. For each window, compare groups per table, cells per table and
   useful FLOPs per table with those in the corresponding stage's
   measured sample. Take the largest ratio, with a floor of one.
   This asks what would happen if the most unfavorable of the three
   costs dominated that window. Adding all three would count much
   of the same work multiple times.
2. Multiply by table count and the larger of measured seconds per
   delivered table and worker service seconds per table divided by
   producer count. The latter includes refusals and unused proposals.
   The 48-core proposal reduces Stage A producers to 45. Keep the
   48 GiB host allocation in all three stages. Do not credit any
   possible improvement from fewer competing workers.
3. Stress this active time by 0%, 10% or 20%. Separately apply a
   multiplier for the extra Stage A host cost. Take the larger of
   the two measured masked runs relative to the unmasked control,
   including all refusals and time spent on unused draws. Compare
   both CPU time and elapsed worker service. The largest ratio in the
   [local sample](cycle-controls.csv) is 5,887.48 / 4,783.16 = 1.23088.
   The separate 20% host stress uses at least that multiplier and
   therefore gives identical results here. This is a conservative
   transfer assumption for a single cycle. It cannot isolate the cost
   of changing the mask rule, since the CPU timings also varied for
   draws without masks.
4. Pack the ordered windows into sessions of at most six hours. At
   each start charge at least 180 seconds or the observed setup time
   if higher. For each additional refill charge the entire observed
   worker time outside the live interval. For the linked alternative
   charge this once per three consecutive Stage A windows. Do not
   split a chain at a session boundary or carry it across stages.
   B and C always pay for each window.
5. Apply the [Modal rates](https://modal.com/pricing) for GPU, CPU and
   memory. Divide by 0.9 to hold back 10% of the total for recovery,
   validation, storage and other costs. This allowance has not been
   calibrated by a full training campaign. Exposure to preemptions,
   queue stalls, long compilation, checkpoint I/O or a rate change can
   exceed it.

The [code](../../../scripts/graph_supply_audit/window_budget.py)
verifies the full plan digest, ordered positions, inventory and
measured resource counts before projecting. The [stage results](window-stage-costs.csv)
include the following cost multipliers. These are ratios of scheduled
work, not measured per-window runtimes.

| Stage | Median | 95th percentile | Largest | Table-weighted charge |
| --- | ---: | ---: | ---: | ---: |
| A | 1.000 | 1.045 | 1.140 | 1.006 |
| B | 1.042 | 1.314 | 1.615 | 1.091 |
| C | 1.082 | 1.461 | 1.799 | 1.145 |

## What survives a slowdown?

Open the [interactive comparison](budget.html) to vary the budget,
duration and refill strategy. The table shows the original generator
with the restored missing-value policy. B and C both keep 24 cores.

| Stage A cores | Pay for a refill | Base time | +10% active time | +20% active time |
| ---: | --- | ---: | ---: | ---: |
| 56 | Every window | $1,124 | $1,224 | $1,324 |
| 56 | Every three A windows | $1,059 | $1,160 | $1,260 |
| 48 | Every window | $1,073 | $1,169 | $1,264 |
| 48 | Every three A windows | $1,013 | $1,109 | $1,205 |

These [sensitivity results](window-stress.csv) use the same positions,
hardware charges and session boundaries for each pair of comparable
assumptions. An independent calculation using rational numbers checked
24 scenarios against all 1,671 planned windows. The $900 preference
would require a materially higher net rate. It is unsafe to rely on
the unsupported assumption of continuous generation at no refill cost.

## What if we also remove shortcuts?

The [separate quality study](signal.md) required extra CPU time for
screening 10,000 inputs and drawing first-passing replacements for 395
of them. Multiply the previous 1.23088 factor by 1.07237 to model
**1.31995 times** the earlier A100 worker service. This assumption
comes from separate samples. A longer run can cost more. Only apply the
increment to Stage A. Retain the same size, task and source quotas.

| A / B / C cores | Base | +10% | +20% | A ceiling before stalls |
| --- | ---: | ---: | ---: | ---: |
| 48 / 24 / 24 | $1,067 | $1,168 | $1,270 | 102.2 tables/s |
| 52 / 24 / 24 | $1,032 | $1,130 | $1,228 | 111.2 tables/s |
| 56 / 24 / 24 | $1,059 | $1,160 | $1,260 | 120.3 tables/s |
| 52 / 20 / 16 | $1,018 | $1,115 | $1,211 | 111.2 tables/s |
| 56 / 20 / 16 | $1,046 | $1,145 | $1,244 | 120.3 tables/s |

All rows use three A windows per refill. The smaller B and C examples
retain exactly 16 and 12 producers with four other cores each. Their
throughput after reducing host allocation has not been measured.
The [full calculation](redraw-price.csv) includes a further 10% increase
in generator time. With both that increase and 20% longer active times,
even 56 / 20 / 16 would cost about $1,255. An independent calculation
reproduced the 45 [price scenarios](../../../scripts/graph_supply_audit/selection_cost.py).
The sensitivity range does not assign probabilities to the scenarios.

The 48-core host would leave a minimum wait of 7.73% at 110.72
tables/s, even with perfectly balanced workers and no transfer cost.
At 52 cores, the mean ceiling of 111.24 leaves barely 0.52 tables/s
of spare capacity. Making the GPU faster can make this worse. A
short test can drain a large buffer and report almost zero waiting
despite a deficit. Use [the queue study](windows.md) and a full live
qualification before adopting an allocation.

## Decision rule

With the 48-core host, the restored missing-value rule and 20% longer
active time, retaining $1,250 as the limit requires at least 83.15
recoverable Stage A tables per paid second. The three-window model
estimates 87.22. The corresponding figures for the additional redraw
rule on 52 cores are 86.09 required and 88.12 projected. Compare those
rates to a sustained run with full cold starts, stalls, checkpoints and
recovery. The fast clock inside one measured interval is insufficient.

Track only committed tables that can be recovered together with both
models, both optimizer clocks and their exact input order. Every paid
second counts, including failed attempts, setup, transfers and refills.
Reserve the two remaining stages before accepting a new Stage A block.
At each checkpoint, subtract already incurred or reserved charges from
the total ceiling, keep the later-stage allowances and contingency,
and reprice the remaining windows. Stop if the remainder no longer
fits. A favorable forecast is never permission to spend.

This is a planning check. There is no controller for an actual 50M
submission in this patch. It neither retrieves final billing nor
starts a cloud job. The earlier test reservations and the proposed
training budget are distinct.

## Sensitivity to the calibration run

Repeating the unmasked control gave the same inputs and proposal
decisions with less CPU time. The [paired controls](queues.md) show how
that changes the estimate. The interactive page uses the earlier
pilot costs, before projecting stalls from the longer exercise.
