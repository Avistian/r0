# What the screened input stream actually costs

The [earlier controls](queues.md) priced masks and a small sample of
shortcut rejections. This experiment applied **both** to all the
proposals needed for 120,000 accepted training inputs. It consumed every
packed batch, computed its digest and released it. It did not train on
these inputs. The input check used the [offline reference](robustness.md)
in the worker at `864ac6178bf61298c12cdfdc80a256489a71d4f3`.

## Count tables, graph fits and failures separately

Each [window](long-screen-cpu-supply.csv) has 40,000 delivered tasks
and exactly 2,600 Equal-weight slots. Every retained proposal contributes
to one slot, regardless of earlier refusals. An extra draw uses the
earlier fit with fresh observations. A failed draw discards that fit.
The maximum is four draws in total per fit.

| Seed | Batches | Distinct delivered fits | Additional draws | Equal-weight | Refusals | Wall seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3670001 | 305 | 30,339 | 7,061 | 2,600 | 82,725 | 4,962.05 |
| 3670002 | 319 | 30,330 | 7,070 | 2,600 | 84,653 | 5,031.01 |
| 3670003 | 316 | 30,388 | 7,012 | 2,600 | 86,597 | 5,003.63 |
| **Total** | **940** | **91,057** | **21,143** | **7,800** | **253,975** | **14,996.69** |

Five local CPU producers delivered 8.00 tables/s including the first
fill. They used 65,545 process seconds and 74,351 summed worker wall
seconds. The sampled peak proportional set size (PSS) was 2.99 GiB.
The parent granted 6,616 new address pages. There were no warnings or
unaccounted speculative responses. These observations came from a
shared host. They cannot establish a five-core rate on Modal.

Scaling the observed reuse ratio to Stage A and charging one fit for
each of the 942,800 later slots gives roughly **38,167,812 distinct
delivered graph fits**, **8,643,470 further disjoint draws** and
**3,188,718 Equal-weight tables** for 50M positions. Only the Equal-weight
slot count is fixed. Each graph identity identifies a fit, with no test of
semantic uniqueness across draws from different seeds. This count excludes
the failed fits whose compute time is still charged.

## Where the attempts went

The [refusal audit](long-screen-screened-cost.csv) reconciles all
373,975 proposals. The ordinary generator, observations, OOB or packing
rejected 250,698 attempts. Of the 123,277 raw acceptances, the additional
check refused 2,398 binary tasks and 879 regressions. The first fitted
binary rule confirmed on the third support slice for 2,034 of the 2,398
flagged tasks. None reached the threshold after shuffling those labels.
The remaining 120,000 proposals became delivered tables.

The support checks themselves occupied only 76.14 worker seconds. The
3,277 excluded proposals cost 553.05 worker seconds including generation.
Counting only this cost would miss their replacement attempts and their
effect on subsequent graph reuse. The total rejection count increased by
21,642 compared with the [masked control](long-masked-cpu-supply.csv).
Actual CPU usage is the basis for service modeling. Discarding expensive
attempts from a timing report would reward poor admission.

The [observation census](long-screen-observation-census.csv) found
14,096 delivered graph tables with missing values. The graph source
accounted for 1,827. Another 6,142 had random masks and 6,127 had
conditional masks. A further 1,350 masked proposals were refused.
Across both sources, 79,558 of the delivered tables (66.3%) had at least
one categorical column. There were 9,250 tables with more than 64
columns. The [distribution](choices.md) remains dominated by small
tables. The [height sensitivity](height.md) studies that tradeoff.

## Why a fast consumer can still run out of work

The [replay](long-screen-window-queue.csv) applies the previously
[measured source ratios](long-screen-host-ratios.csv) to the work at each
address. The 120,000 positions cost 51,046.59 calibrated worker seconds.
The independent warm learner timing model requires 908.65 active seconds,
about **132 tables/s**. The first ready groups can absorb only a temporary
imbalance between the available and requested rates.

| Producers plus 3 cores | Mean capacity | Exposed wait | Sustained floor | Floor with +10% service | Floor with +20% service |
| --- | ---: | ---: | ---: | ---: | ---: |
| 45 | 105.79/s | 18.45% | 19.90% | 27.18% | 33.25% |
| 49 | 115.19/s | 11.81% | 12.78% | 20.71% | 27.32% |
| 53 | 124.59/s | 5.25% | 5.66% | 14.23% | 21.38% |
| 61 | 143.40/s | 0% | 0% | 1.29% | 9.51% |

These rows use the screened trace alone. They exclude the 1% jitter
allowance and the higher cost floor from the short paired cycles.
They do not give the budget an automatic benefit for a faster warm
learner. For example, 53 workers can supply 110.72 tables/s on average
in the first case but run short of 132.06/s. This explains how the
earlier 56-core A100 trial could pass its input-wait check, while a
faster learner and a stricter generator could miss the same threshold.

At **30%** active MFU on these specific 120,000 tables, the demand
clock needs 427.21 tables/s. With 61 workers the exposed wait is
65.62% and the sustained shortfall is 66.43%. At **50%** the figures
are 79.37% and 79.86%. At 30%, even perfect scheduling needs more
than 2.83 times the measured supply rate for under 5% wait. This is a
lower bound **before** dispatch losses and cost headroom. It differs
from a full-width-only test because useful work per input differs.

## Separate a new draw from a slower machine

The [paired costs](full-proposal-cost.csv) use the same 120,000 positions
in the masked control and the screened rerun. They retain the same draw
for 107,847 positions, and the same sequence of attempts for 107,715.
CPU time rose from 59,115 to 65,545 seconds, a factor of 1.109. Even the
fixed sequences took 1.043 times as much CPU. Dividing by that control
gives 1.063. Summing that adjustment separately by role gives 1.068.
For worker wall time the comparable ratios are 1.118, 1.054, 1.061 and
1.067. The adjustment estimates sensitivity to other host load. It can
remove real work because even an unchanged sequence runs extra checks.

The original 10,000-position [paired study](short-proposal-cost.csv)
produced a larger corrected effect of about 10–11%. The long study's
per-role CPU adjustment multiplied by the adverse 1.284 mask factor
would imply roughly 1.371 times the original total. For spending
decisions I kept the prior, slightly higher 1.377 protection. The raw
screened times, CPU multiplier, dispatch allowance and additional
stresses have separate [receipts](queue-inputs.csv). These are
sensitivity checks on the cost of a stricter producer. They cannot
measure its effect on a trained model.

## Where the time goes

The [accounting script](screen_bottleneck.py) matches the saved trace
and plan hashes, multiplies each local CPU duration by the corresponding
[host ratio](long-screen-host-ratios.csv), and sums **all** attempts.
The calibrated total agrees with the [queue](long-screen-window-queue.csv).
This includes the work that produced no training example. The local
filter and packing columns are unscaled elapsed times and are already
part of each attempt. Adding them again would double count work.

| [Requested role](screen-costs.csv) | Proposed | Used | Refused | Modeled worker s | Of which refused |
| --- | ---: | ---: | ---: | ---: | ---: |
| Typed binary, minority quota | 154,532 | 20,160 | 134,372 | 18,898 | 17,202 |
| Typed binary, other | 45,156 | 15,240 | 29,916 | 5,248 | 4,145 |
| Typed multiclass and regression | 40,789 | 6,600 | 34,189 | 5,342 | 4,432 |
| Native | 46,493 | 23,352 | 23,141 | 4,293 | 1,940 |
| History | 29,317 | 23,424 | 5,893 | 3,088 | 625 |
| Nine-wide | 26,070 | 23,424 | 2,646 | 3,261 | 291 |
| Equal-weight | 31,618 | 7,800 | 23,818 | 10,915 | 9,075 |
| All | 373,975 | 120,000 | 253,975 | 51,047 | 37,710 |

The minority quota accounts for 16.8% of delivered tables and 37.0%
of worker service. In that stratum alone, 6,841 worker seconds went to
proposals outside the required class interval and 6,585 to constant
targets. Equal-weight accounts for 6.5% of the tables and 21.4% of
service. Most of its lost time went to the unpredictability filter.
These figures include the preceding generation cost, so speeding up
the decision itself cannot recover the whole amount.

An intentionally unrealistic bound is useful here. At 30% active MFU,
61 workers must spend **less than 18,036 worker seconds** to supply
these inputs with less than 5% wait. Successful proposals alone take
13,337. If successful work costs the same, more than **87.54%** of the
cost of refusal has to disappear. At 50%, even free rejection leaves a
22.91% wait floor. See [the calculation](screen-limits.csv). The counts
and selection rule must remain visible when testing any speedup. Skipping
the minority quota, filtering less often or substituting an easier family
would change what the learner sees.
