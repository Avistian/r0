# Making the 50M budget testable

> Earlier experiment. Use [the corrected forecast](decision.md) for
> the current quotas, queue settings and host costs.

I would hold **$1,250 as the planning ceiling** for both specialists
together. I would keep the 4,096 / 25,000 / 60,000 stage limits and
use the 128-row lower bound as the next qualification candidate. It
preserves the intended class and family counts and reduces the cost of
the most difficult short multiclass cases. It still needs a scientific
quality check. Neither the $900 preference nor 30% MFU has been achieved.

## What changed in Stage A

The [earlier option](budget.md) gives 2% of tables a log-uniform height
between 64 and 256. The revised option uses 128 to 256 for that 2%.
Apply the change to every source and both heads. All other components
keep their probabilities. See the [complete recipe](choices.md).
The largest change in the analytical height CDF is about 0.01. The
expected work per table rises by 0.14%. These are distribution design
choices. [Per-column generator parity](parity-checks.md) is a separate
experiment on matched inputs.

To stress the worst admission cases, select Equal-weight multiclass
slots with fewer than 32 rows per class or more features than
half the number of rows. Sort by classes × width / rows and retain the ten
most extreme slots in distinct windows. [The executable rule](../../../scripts/graph_supply_audit/pressure.py)
uses the exact inequalities `N < 32k or N < 2F`. Give each isolated case
its original starting address and the first available overflow pages.
A busy production pool may grant different overflow addresses.

| Ten deliberately difficult cases | Attempts | Refused | Worst attempts | CPU seconds |
| --- | ---: | ---: | ---: | ---: |
| Original schedule | 3,282 | 3,272 | 825 | 4,760.9 |
| Short-tail quantile mapped to 128–256 | 1,091 | 1,081 | 287 | 1,725.7 |
| New schedule, extreme cases reselected | 736 | 726 | 234 | 1,046.2 |

All 30 requests were admitted within the fixed 2,048-attempt ceiling.
The [matched exercise](pressure-pair.csv) preserved width and class count
and reduced CPU time on eight of ten cases. The [new extremes](pressure-new.csv)
are a different sample. These deliberately selected tails cannot estimate
a speedup for average training. Every refusal contributes to the cost.

## Measured handoff

The [A100 run](https://modal.com/apps/pszar92/r0-367/ap-pmXnRK5xMUGY790Ko7qmhs)
used 56 physical cores including 53 generation workers, one A100 80 GB,
48 GiB of host memory, two specialists and a bounded 64-page shared buffer.
[The combined clock](linked-summary.csv) covers 12,000 tables in 108.381 s,
110.72 tables/s, 54 optimizer updates and 8.49% MFU. The device peak was
70.70 GiB. Maximum sampled container memory was 23.81 GiB over 21 samples.
There was no high-water reading, so the true peak is unknown. Cold fill took
32.11 s and was charged separately. The total worker packet took 152.77 s.

| Window | Tables | New graph fits | Further draws | Equal-weight | Refusals | Updates | Wait |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 10,000 | 7,460 | 1,890 | 650 | 16,647 | 44 | 0.049% |
| 1 | 2,000 | 1,493 | 377 | 130 | 3,107 | 10 | 0.030% |

[Both windows](linked-windows.csv) share one set of workers. Only
preparation may cross the boundary. All 2,000 tables in the second window
were ready before the final batch of the first window. The first exposed
wait after the handoff was 0.000199 s. Total wait was 0.0493 s. Eight
speculative successes and 67 extra refusals consumed CPU without training
credit. The shorter test is the only A100 observation for this recipe.

The [revised schedule](schedule-short128.csv) has the same 50M accepted
table target and the same three stage totals as the [original](schedule.csv).
It has 461,232 proposed batches, 1,384,578 tables at least 128 features wide
and 1,496 exactly 512 wide. The long stages are unchanged. The scheduler
originally specified 61 producers for the new height law. Re-expanding all
1,227 A windows with 53 producers confirmed every planned batch, slot,
seed, shape and count against the previous digests after accounting for the
worker field. Full window identities changed. The modeled prices did not.

## Price the same inventory under pressure

The [revised forecast](short-cost-fixed.csv) extrapolates the linked
12,000-table interval to the 40,000-table windows. It uses the two long-stage
observations unchanged. [Prices and contingency](budget.md) cover the full
CPU allocation as well as RAM and GPU, startup, window gaps and a reserve
equal to 10% of the total. These estimates are separate from reservations
made for qualification. No production funds are reserved.

| Window policy in A | Base | +5% work time | +10% | +20% |
| --- | ---: | ---: | ---: | ---: |
| Continuous feed in every stage | $979 | $1,028 | $1,078 | $1,175 |
| Refill every window | $1,099 | $1,148 | $1,196 | $1,294 |
| Refill after two A windows | $1,051 | $1,099 | $1,148 | $1,246 |
| Refill after three A windows | $1,034 | $1,083 | $1,132 | $1,230 |

The last two policies charge every refill in B and C. They use 80,000
or 120,000 tables between A refills, including a short final group. A
six-hour session cannot split a group. At 20% slower work the three-window
case has only **$19.89** of margin beyond the reserve. In the [earlier
version](cost-fixed.csv) the corresponding totals are $1,250.46 for pairs
and $1,223.51 for triples. The first exceeds the cap.

Use a minimum sustainable Stage A rate as an early warning. Price B and C
first and subtract them from the ceiling. Solve for the minimum A rate
including stalls that still leaves enough time to pay for each start and
refill. Keep all 49,057,200 A tables. The [stage breakdown](short-cost-stages.csv)
and [break-even rates](short-minimum-rate.csv) make the planning assumptions
inspectable. A higher required rate signals less room for production overhead.

| Ceiling | Later-stage work time | Window policy | Minimum A tables/s | Modeled A tables/s with same slowdown |
| --- | --- | --- | ---: | ---: |
| $900 | Measured | Continuous | 123.13 | 110.72 |
| $900 | Measured | Every window | 148.21 | 110.72 |
| $1,250 | Measured | Every window | 92.87 | 110.72 |
| $1,250 | +10% | Every window | 94.77 | 100.65 |
| $1,250 | +20% | Every window | 96.80 | 92.27 |
| $1,250 | +20% | Three A windows | 90.35 | 92.27 |

These are thresholds for the stated allocations and observed cold costs.
Recalculate them from real elapsed time before increasing scale. Always
hold the remaining B and C allocations back. The lower price assumes
training can consume the distribution efficiently. Budget and compute
qualification remain independent gates.

## What a deeper buffer can absorb

The [trace simulation](../../../scripts/graph_supply_audit/queue_model.py)
replays recorded service times and proposal outcomes at the original batch
shapes. A slow current batch holds its own window open. The next one may
already have CPU workers, but none of its ready tasks can train early.
All the input and learner timings come from the three A100 runs above and
in [the original plan](budget.md).

1. Compare simulated and measured waits on each original packet. Assume
   workers started three seconds into the recorded cold interval. The
   model sees zero wait for each, compared with 0.654%, 0.831% and
   0.046% measured. It omits process, staging and transfer overhead.
2. Combine the two original 40k traces in both orders, repeating one for
   each three-window exercise. For the revised recipe, repeat the first
   10k part of the linked run four times per window. These repetitions
   test queue timing only. They neither count as new data nor sample
   unseen tail events.
3. Stretch the **CPU service time only**, hold measured learner group
   times fixed and measure the stalls in the simulated event sequence.
   Retain the minimum wait implied by aggregate service time separately.
   Warm buffers can hide that deficit in a single short trace. Extra
   speculative attempts can differ when scheduling changes. The capacity
   bound charges the larger of replayed and recorded worker time.
4. Re-run the 120k timing exercises with 96 staging pages. Each holds up
   to 16 MiB. This raises reserved staging space from 1 to 1.5 GiB. Keep
   the measured GPU policies and the long-stage buffers unchanged.

| Input timing source | Workers | Pages | Unchanged CPU | +10% CPU | +20% CPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Worst of both 40k orders | 61 | 64 | 0% | 2.69% | 11.90% |
| Worst of both 40k orders | 61 | 96 | 0% | 3.20% | 11.65% |
| Linked 10k prefix | 53 | 64 | 2.93% | 5.55% | 8.04% |
| Linked 10k prefix | 53 | 96 | 0% | 0% | 0.41% |

In the shorter trace one 198 × 475 bundle of ten imbalanced binary
tasks used 103.4 worker seconds. Starting such cases earlier can hide
their latency. [All scenarios](queue-stress.csv) include both a measured
input count and a modeled count. For 30% and 50% MFU the scenario scales
the measured learner durations to the mean FLOP demand of the recipe.
Even 61 workers on the revised trace would spend about 61% and 76% of
the learner interval waiting. A larger buffer cannot repair a sustained
service deficit. [Mean demand](short-cpu-demand.csv) gives a separate check
using both linked windows and their full set of CPU attempts.

The estimates do not establish that the revised schedule will have shorter
queues out of sample. The 96-page option needs a fresh A100 verification
before relying on it. No paid job used that setting.

## Next checks

A [longer exercise](queues.md) uses three new 40,000-table windows
drawn directly from the proposed address space. Read it alongside
the [higher-cost window estimates](window-pricing.md), the [observation
control](observation.md) and the [support checks](signal.md) before
interpreting the earlier forecasts.
