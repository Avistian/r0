# Can a prefilled queue hide an input shortage?

> Earlier experiment. Use [the corrected forecast](decision.md) for
> the current quotas, queue settings and host costs.

Yes. The [first local cycle](cycle-window-queue.csv) has 10,000 new
masked inputs. Charging each worker for all its proposals and assigning
45 producers gives an estimated ceiling of **110.29 tables/s**. Warm
group times predict **123.49 tables/s** of demand. A queue simulation
shows **zero** wait. It already has at least 1,200 tables ready when
the clock starts. A continuously running learner at those rates would
lose at least 10.69% of its time to starvation once it used up the lead.
All estimates here are for one host. No GPUs ran in this exercise.

## Make the first batch available sooner

A long sequence of rare-class requests can leave many output groups
partly filled. Groups contain a single specialist and shape. A missing
slot holds back its whole group. There are two changes to the queue.

1. For the new masked candidate, prioritize whole groups up to 1,200
   initial tables. Keep every slot. The [initial simulation](first-batch.csv)
   uses known costs. It is not a measurement of new GPU behavior.
2. After 16 failures a slot must move to a high address page. A successful
   draw from that page cannot be the parent of the next slot, whose first
   address is lower. The address ordering rule already forbids that
   combination. Allow another worker to start the independent suffix.
   Only release it once. Record the original grant and keep the first
   eligible result for each slot. This does not allow extra observations
   from the same graph.

The [actual two-worker CPU replay](masked-cpu-match.csv) of 84 groups
retained every model input, including normalized values, support, labels,
slot order, 17,257 refusals and all 394 overflow grants. The time to the
first batch fell from 578 to 169 seconds. Reaching at least 1,200
tables took 433 seconds versus 909. But total time only changed from
2,960 to 2,941 seconds. Giving these changes a large throughput credit
in the training budget would be a mistake. The [earlier replay](queue-release.csv)
repeats a historical 10k prefix to model a longer stretch. Repeating it
does not reveal any new slow cases.

## Estimate the rate of the learner on new groups

The [calculation](../../../scripts/graph_supply_audit/window_wait.py)
uses three existing A100 packets. Each update records a group of
`b` tables, `n` rows and `f` columns. Fit five nonnegative terms to the
time per group using ordinary least squares. Reject a fit with a missing
dimension or a negative coefficient. The inputs are a constant, `bn`,
`bnf`, `bnf²` and `bn²`. They represent dispatch, rows, cells, row
attention and attention over examples. This timing model does not
replace the model FLOP counter.

Remove each entire trial in turn, fit on the other two, and predict the
held-out groups. In each trial omit the first five groups when fitting
and scoring. The last column sums positive underpredictions on those
first five. The absolute error column sums absolute group errors before
dividing by measured warm time.

| Held out | Warm groups | Warm seconds | Total error | Absolute error | Early excess seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| 40k, first | 318 | 306.88 | −1.36% | 4.88% | 5.74 |
| 40k, second | 302 | 294.75 | −0.05% | 2.73% | 15.75 |
| 12k, linked | 99 | 92.87 | +3.21% | 4.35% | 10.87 |

The [held-out errors](cycle-group-errors.csv) describe those three
packets. They cannot bound the error on a new mixture. Fit all three
for the final [coefficients and input hashes](cycle-fit-receipt.csv).
Use the faster warm predictions to challenge the feeder. To test 30%
or 50% demand, divide the actual planned useful FLOPs of each group by
that fraction of the A100 dense BF16 peak instead.

## Estimate the service time of each worker

Use the first 10,000 slots of the linked run and an unmasked CPU control
on the same planned positions. Divide worker seconds on Modal by local
CPU seconds within each of [seven sources](cycle-host-ratios.csv).
Use that source multiplier for each local proposal, including refusals
and unused candidates. The host, load and processor instructions differ.
This is a calibration by role. It does not assert identical draws on
two hosts. Never project less aggregate work per table than in the live
12,000-table input trace.

Replay the resulting durations through the queue, on 96 pages of 16 MiB
each. Workers begin three seconds into the recorded cold interval.
Require prefill, charge each completed group its estimated learner time,
preserve all window boundaries and record exposed queue stalls. In each
scenario keep the slower of total observed and simulated worker demand
for the separate long-run capacity check. The model omits network and
staging overhead. See [the mechanism](../../../scripts/graph_supply_audit/queue_model.py)
and [its error on older runs](windows.md).


## Three new windows from the proposed address space

The [unmasked CPU trace](long-cpu-supply.csv) uses the first 120,000
positions starting at seed 3,670,001. It runs with five producers and a
consumer that checks and hashes each packed group as soon as possible.
No table is repeated to make the interval longer. The 940 groups take
12,436 seconds to deliver locally. Timings across windows include work
that can start in advance. Do not equate any single local rate below
with a rate on Modal. The peak sampled process-tree PSS was 2.89 GiB,
including shared pages charged proportionally.

| Window | Tables | Graph fits | Further draws | Equal-weight | Refused proposals | Local tables/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 40,000 | 29,987 | 7,413 | 2,600 | 71,592 | 9.63 |
| 2 | 40,000 | 30,003 | 7,397 | 2,600 | 73,510 | 8.72 |
| 3 | 40,000 | 30,050 | 7,350 | 2,600 | 76,610 | 10.82 |
| Total | 120,000 | 90,040 | 22,160 | 7,800 | 221,712 | 9.65 |

These are distinct fitted graph identities and accepted draws. Excluded
proposals still count toward cost. Projecting the observed reuse ratio
onto all Stage A slots gives about 36.81M fits in A. Adding 942,800
unique B and C fits gives about 37.75M fits in all, plus 9.06M
additional draws and 3,188,718 Equal-weight tables. This is the earlier
policy, including its **old filter**. Its process log recorded overflow
warnings. Keep this trace only as a control. The new filter refuses
arithmetic overflow before it can count as a successful OOB test.

### Replay the baseline with the new scheduling rules

Use the same 940 groups with the faster initial fill and suffix release
policies in simulation. This models 2,648 releases. It does not change
the observations in the control. The [complete replay](long-window-queue.csv)
charges 43,343 worker seconds after per-role scaling. The unblocked warm
learner would take 908.67 seconds at about 132 tables/s.

| Producers plus 3 cores | Mean supply limit | Wait | Wait with +10% service | Wait with +20% service |
| --- | ---: | ---: | ---: | ---: |
| 45 | 124.59/s | 6.32% | 13.33% | 20.36% |
| 49 | 135.66/s | 0.03% | 7.07% | 13.43% |
| 53 | 146.74/s | 0% | 1.19% | 7.70% |
| 61 | 168.88/s | 0% | 0% | 0% |

For the 30% and 50% demand targets, even 61 producers show **59.56%**
and **75.73%** estimated wait over three windows. Their corresponding
steady-state floors are 60.47% and 76.28%. Startup inventory explains
why the finite waits can dip below these floors. The earlier, favorable
[maximum-width result](step0f.md) applies to a different workload.


## How much does local calibration vary?

I repeated the original unmasked cycle with two workers. All 84 batch
digests, 26,746 non-speculative proposal outcomes and 370 address grants
[matched](control-replay-cpu-match.csv). This is a same-host test. Rate
can change even when inputs match.

| Per 10,000 accepted tables | Worker CPU seconds | Worker elapsed seconds | Consumer elapsed seconds |
| --- | ---: | ---: | ---: |
| [Control](control-cpu-supply.csv) | 4,304.59 | 4,783.16 | 2,405.67 |
| [Identical replay](control-replay-cpu-supply.csv) | 4,152.82 | 4,585.65 | 2,305.80 |
| [Masked](previous-cpu-supply.csv) | 5,235.60 | 5,887.48 | 2,959.85 |
| [Masked replay](masked-cpu-supply.csv) | 5,254.24 | 5,847.99 | 2,941.49 |

The unmasked replay used 3.53% less CPU time and 4.13% less worker
elapsed time. Recalibrating each of the seven sources on that replay
would increase the estimated worker demand of the unmasked 120k trace
from 43,343 to 45,140 seconds. The [calibration check](control-stability.csv)
includes each source and the ratio obtained by pooling all sources.
For the per-role estimate sum the seven source rows. Do not include
the pooled row.

The largest relative worker cost across both masked and both unmasked
runs is now 5,887.48 / 4,585.65 = 1.28389. The [earlier calculation](window-pricing.md)
used only the first unmasked control. Applying the same separate 7.24%
allowance for shortcut replacements increases the historical CPU
multiplier from 1.31995 to 1.37680. With no further queue charge and a
20% duration penalty the earlier $1,228 forecast on 52 / 24 / 24 cores
would rise to $1,263. On 54 / 24 / 24 it would cost $1,244. The latter
is only $6 below the limit. The envelope depends on host timing noise as
well as the cost of the new policy.

## Separate screening work from machine load

I paired the [short streams](short-proposal-cost.csv) by group and
scheduled position. The [comparison](compare_supply.py) includes the
entire sequence of attempted addresses, parents, draw numbers,
dispositions and rejection reasons. All speculative attempts still count
toward CPU time. Of 10,000 positions, 9,051 kept the same final draw and
9,037 kept the same whole sequence. [Fifteen of 84 batches](short-group-overlap.csv)
kept all their draw identities. Only those 15 had identical input hashes.

| Worker clock | Control seconds | Screened seconds | Ratio |
| --- | ---: | ---: | ---: |
| Elapsed, all | 5,887.48 | 5,171.40 | 0.8784 |
| Elapsed, unchanged sequences | 3,580.87 | 2,835.96 | 0.7920 |
| CPU, all | 5,235.60 | 4,573.20 | 0.8735 |
| CPU, unchanged sequences | 3,194.35 | 2,516.83 | 0.7879 |

The clocks reflect changes in load on the shared machine. As a sensitivity
check, divide the all-position ratio by the unchanged-sequence ratio.
This gives 1.1091 elapsed and 1.1086 CPU. Estimating the correction
separately within each of seven producer groups, applying each factor to
its screened total and summing gives 1.1012 and 1.1009. These estimates
assume that the same timing change applies to the replaced sequences.
Even unchanged inputs pay the cost of inspecting the shortcuts, so the
correction can absorb a small part of the overhead. This is a sensitivity
check, with no speedup credit. The separate 10% CPU stress on top of
the earlier 7.24% replacement allowance covers both short-cycle estimates.
The [original](short-control-families.csv) and
[screened](short-screened-families.csv) family breakdowns include failed
and unused attempts. Time credited to OOB refusals is the complete CPU
cost of those proposals, including generation.

## Does moving a slow batch forward help?

I tested a [dispatch change](order-sensitivity.csv) in a simulation.
Keep the first 256 work assignments in their original order. Next,
prioritize at most four typed batches of width at least 96 with either
rare binary or multiclass labels. Rank them by width times the square
root of the number of slots times the class count, using five for rare
binary. Also treat eligible batches as urgent when a new page opens.
The other rows vary the protected prefix and urgency independently.
The score only uses scheduled attributes. No CPU work disappears.

For the 256-assignment variant, the change in mean time from setup to
completion was −14.56 s on the screened 10k check and −24.82 s in one
40k A100 trace. It was +0.87 s on the other 40k trace and +0.55 s on
the 120k unmasked trace. The first ready batch also arrived later. These
are simulations across worker counts and service multipliers, with fixed
learner times. The policy does not earn capacity or budget credit.

## Three masked windows

The [masked control](long-masked-cpu-supply.csv) retained the same
940 batches and 120,000 slots. The five local CPU workers ran in a
shared environment. Delivery took 13,410.52 s including the first fill.
That is 8.95 tables/s locally and 66,498 worker seconds summed across
the producers. The largest PSS sample was 2.93 GiB. The process log
contained no warnings or errors. There were 5,834 grants for attempts
beyond a slot's initial address block. No attempt is counted as a
delivered table solely because the worker requested a fresh address.

| Window | Graph fits | Further draws | Equal-weight | Refused proposals | Tables/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 30,065 | 7,335 | 2,600 | 74,521 | 9.56 |
| 2 | 30,078 | 7,322 | 2,600 | 77,747 | 9.14 |
| 3 | 30,098 | 7,302 | 2,600 | 80,065 | 8.25 |
| All | 90,241 | 21,959 | 7,800 | 232,333 | 8.95 |

The [observation census](long-masked-observation-census.csv) found
14,055 accepted graph tasks with missing values, including 1,814
from the source itself. The additional masks included 6,152 random
and 6,089 conditional cases. Of 13,153 masked proposals, 912 failed.
Equal-weight has no corresponding missingness field. Across both
sources, 79,472 delivered tasks had at least one categorical feature
and 9,250 had more than 64 features.

Scaling these draw counts to 49,057,200 Stage A slots, then adding
942,800 later fits, gives roughly **37.83M distinct graph fits,
8.98M additional draws and 3.19M Equal-weight tables**. This assumes
the reuse frequency transfers. Only the sample was generated. The next comparison measures a stricter admission rule.

The [calibrated replay](long-masked-window-queue.csv) charges 46,103
worker seconds, including every refusal. The unblocked warm learner
requires about 132 tables/s over this sample. Compare exposed wait with
the idealized lower bound on sustained wait, which ignores prefill.

| Producers plus 3 cores | Mean capacity | Exposed wait | Sustained floor | Floor with +10% service | Floor with +20% service |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45 | 117.13/s | 9.78% | 11.31% | 19.37% | 26.09% |
| 49 | 127.54/s | 2.29% | 3.43% | 12.21% | 19.52% |
| 53 | 137.95/s | 0% | 0% | 5.04% | 12.95% |
| 61 | 158.77/s | 0% | 0% | 0% | 0% |

These rows exclude a further allowance for dispatch jitter. A short
queue trial can pass when sustained supply fails. For example, with
53 producers and 10% longer service the simulated wait is 3.77% yet the
long-run floor reaches 5.04%. With 61 producers and the 30% MFU demand
clock, exposed wait is 62.04% with a 62.83% sustained floor. At 50%
the two figures reach 77.22% and 77.70%. These simulations represent
the masked control without the extra shortcut check. The stricter
budget calculation also retains a floor from the earlier paired cycles.
