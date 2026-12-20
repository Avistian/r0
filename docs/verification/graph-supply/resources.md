# What would have to get faster?

> Earlier experiment. Use [the corrected forecast](decision.md) for
> the current quotas, queue settings and host costs.

For the [linked 12,000-table A100 trial](linked-summary.csv) I reconciled
all 31,829 worker proposals. A [separate audit](../../../scripts/graph_supply_audit/worker_cost.py)
checks the retained trace against the run digest. Each proposal gets charged
once. The [work breakdown](worker-cost.csv) adds up simultaneous worker
durations. These totals are neither the learner clock nor the invoice.

| Outcome | Proposals | Worker seconds |
| --- | ---: | ---: |
| Delivered | 12,000 | 1,194.72 |
| Refused, including speculative attempts | 19,821 | 2,806.39 |
| Successful but never used | 8 | 3.58 |
| Total | 31,829 | 4,004.69 |

Rejections used 70.1% of the worker time. To test whether a target is
predictable, workers usually need to generate the table first. Of the 4,005 worker seconds, only about 115 seconds
were recorded inside completed OOB tests and 39 in packing. Failed
operations may lack a completion timer. The full wall-time ledger retains
their expense. The single largest source group was the 2,016 imbalanced
binary tasks at about 1,372 worker seconds including their failed draws.

## Rate needed if the model improves

For target utilization `u`, call the training FLOPs per table `w`.
The [A100 SXM](https://www.nvidia.com/en-us/data-center/a100/) dense BF16
ceiling is 312 trillion FLOPs per second. A learner consuming
`q = u × 312e12 / w` tables per second can tolerate a strictly smaller
than 5% delay only if worker supply exceeds `0.95 × q`. Dividing all
worker seconds by the number of producers assumes perfect balancing.
It cannot model tails, copy delays or queue starvation.

| Stage A target | Target tables/s | Producers | Worker seconds available per 12k | Minimum speedup |
| --- | ---: | ---: | ---: | ---: |
| 30% MFU | 424.6 | 53 | 1,577 | >2.54× |
| 30% MFU | 424.6 | 61 | 1,815 | >2.21× |
| 50% MFU | 707.7 | 53 | 946 | >4.23× |
| 50% MFU | 707.7 | 61 | 1,089 | >3.68× |

Figures are rounded in this table. The [unrounded results](worker-break-even.csv)
show that 61 producers at the recorded cost would have to eliminate
over 78% of all time currently spent on refusals to support the 30%
target through that change alone. At 50%, even an impossible free test
for all rejected and unused proposals leaves a 13.4% wait floor. The
positive [paced full-width trials](step0f.md) have far fewer tables to
generate per second. No one should use that success to certify the short
variable-size mixture. The current GPU is slower than either target.

## Budget sensitivity

Use [the same Stage A, B and C table counts](schedule-short128.csv),
the same 48 GiB host limits, the same observed learner time, the same
6-hour session bound and the same 10% reserve. A smaller host gets
proportionally fewer Stage A workers, three additional coordinating
cores and zero credit for faster execution. For B and C, the hypothetical
smaller allocations keep the same 16 and 12 workers with four additional
cores. The [resource calculations](resource-options.csv) assume only
one container. Rates follow [Modal pricing](https://modal.com/pricing).
All dollar amounts below are estimates for the entire 50M, including
both specialists and all stages.

| Cores A / B / C | Refill policy | Base | 10% longer | 20% longer |
| --- | --- | ---: | ---: | ---: |
| 56 / 24 / 24 | Every window | $1,099 | $1,196 | $1,294 |
| 56 / 24 / 24 | Three A windows | $1,034 | $1,132 | $1,230 |
| 48 / 24 / 24 | Every window | $1,041 | $1,133 | $1,225 |
| 48 / 24 / 24 | Three A windows | $980 | $1,073 | $1,166 |

Only the first row's resource sizes have direct timing for each stage.
Three consecutive full Stage A windows overlapped on that device remain
unmeasured. The alternative saves about $58 at ordinary refill cost.
At 45 workers even a separate 20% increase in proposal duration leaves
the average service rate just above the recorded GPU rate. This is a
narrow margin. Scheduling and changes to the task law can erase it.

The optimistic $890 row in the resource file uses 44 / 20 / 16 cores,
no loss of speed and uninterrupted generation after each session starts.
A normal refill pushes that estimate to $999. I would not use $900 as
the approval threshold for starting a 50M run today.

These extrapolations describe the original C128 trial, before the
[missing-value rule](observation.md) was replayed on new draws. The
cost auditor refuses to label a mismatched input plan as measured.

## Does repeating the measured run fit?

Only changing the time denominator moves the estimated total from
**$971 to $1,315**. The first charges synchronized updates, including
exposed wait, but omits initialization and refills. The second keeps
every second of the original worker runs, effectively restarting just
as often as in the measurements. It omits any additional billable
time outside those workers. Both are simple extrapolations of the raw
A100 trials with the proposed table counts and a 10% reserve, before
any cost for the restored masks, new screen or heavier windows.

| Trial | Tables | Timed s | Cold s | Worker s | Timed tables/s | Including cold | Whole worker | Timed USD | Whole worker USD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [A](linked-summary.csv) | 12,000 | 108.38 | 32.11 | 152.77 | 110.72 | 85.41 | 78.55 | 781.37 | 1,101.36 |
| [B](variable.csv) | 2,400 | 298.65 | 31.91 | 341.42 | 8.04 | 7.26 | 7.03 | 132.81 | 151.82 |
| [C](variable.csv) | 1,200 | 435.28 | 31.66 | 477.76 | 2.76 | 2.57 | 2.51 | 56.68 | 62.21 |

Take `wall_s` for `linked`, `long25` and `long60` from the
[worker receipts](a100-packets.csv). The elapsed clocks are nested.
Do not add cold or timed seconds to a complete worker duration.
Initialization can overlap other work, such as compilation.
Cold time is not measured input starvation.

Multiply proposed tables by worker seconds per table and the
[resource rate](https://modal.com/pricing), then divide by 0.90. This
uses 56 / 24 / 24 physical CPU cores, 48 GiB and one A100 80 GB in each
stage. For example, A costs $0.00158716 per second. Keeping those
whole-worker B and C allowances, A must sustain 83.51 tables/s for
$1,250 or 126.12 for $900 across all charged seconds. At the observed
78.55 the respective estimates are **47.09M and 31.50M tables**,
including B and C. These estimates are only a way to interpret the
clock. They are not new choices of table counts or a measured bill.

The [window calculation](window-pricing.md) instead charges sessions
and refills explicitly. It also accounts for changing work per window.
Its minimum sustained rates can therefore differ. A fast timed
interval alone cannot justify a 50M commitment.

## Why a faster categorical sampler has no budget credit

A stand-alone specialization retained the two length-one beta draws and
their floating-point operation order, while avoiding generic configuration
and probability setup. In 120 independent seed blocks of 1,024 choices the
probability vectors and the following RNG state all matched the reference
on this processor. That is a check on the subroutine. I also ran a
[paired proposal trial](categorical-trial.csv) on the full CPU path.

I excluded 2,240 addresses used during development. I selected 3,072
other fresh graph proposals from the screened 10k cycle in SHA-256 order
of `choice-stream-strict1-{address}`. There were no siblings or
Equal-weight proposals. Each address ran twice per implementation, in
alternating ABBA and BAAB order. This includes observation processing and
packing on acceptance. It stops before the separate shortcut diagnostic.
The digest covered the decision, non-timing metadata and any packed input,
support, labels and normalization. All four executions agreed in all
3,072 cases. The raw timing record has SHA-256
`51618d194884f1963d98554bcca7680f02218dfdd6f34dc891ae522967f2c92d`.

| Summed time | Current | Candidate | Ratio | 95% resampling interval |
| --- | ---: | ---: | ---: | ---: |
| CPU | 996.66 s | 951.74 s | 0.955 | 0.895–1.019 |
| Elapsed | 1,502.79 s | 1,449.75 s | 0.965 | 0.876–1.064 |

I resampled consecutive blocks of 16 addresses 5,000 times with seed
367742. The intervals include parity. The CPU ratio was 0.907 when A ran
first and 1.004 when B ran first. The shared test machine also ran other
workers. This cannot justify a sustained saving or establish cross-host
identity. The specialization stays out of the shipped generator.

## Resolve the pinned sampler's modules once

The graph worker originally copied and searched the complete Python
module registry for each proposal. The local timing environment had
3,385 entries. The [updated worker](../../../scripts/graph_supply/graph.py)
loads the 14 verified graph modules once. On every draw it checks that
their identities still match, then gives them private random streams for
that proposal. The streams are removed on exit, including on exceptions.
The host generators and subsequently imported modules remain independent.

For the [setup test](binding-cost.csv) I used four matched seed
blocks. Each execution started a new interpreter. The order was ABBA
followed by BAAB, where A is the original installation. After 500
warmup draws I timed eight groups of 500 entries and exits with no
graph work in between. Over 16,000 timed calls per implementation the
mean CPU time fell from 1,003 to 308 microseconds per call. Medians of
the 32 block means were 895 and 256 microseconds respectively. The
warmup hashes cover 77 NumPy uniforms, 13 Torch normals and one Torch
permutation of length 43 per seed. All four paired hashes agreed.

I then [reconstructed complete batches](binding-replay.csv) from the
first screened 40k window, starting at batch zero until reaching at
least 512 slots, plus its widest and tallest groups. The eight distinct
batches held 737 slots, including 138 additional draws and 50
Equal-weight tasks. I reproduced 1,659 refused proposals and all 737
admissions, including their screening results. The model input hashes
matched for every group, including query labels and normalization. I
also compared both global RNG states before and after the replay.
Times in this second file are cumulative. The replay checks fidelity
on one processor, without measuring any sustained throughput gain.
No deduction for this optimization enters the price projections.
