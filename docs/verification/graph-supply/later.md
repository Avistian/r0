# Preparing the 25k and 60k stages

> Earlier experiment. Use [the corrected forecast](decision.md) for
> the current quotas, queue settings and host costs.

The live reference for B is a [2,400-table run](variable.csv) at 8.04
tables per second, 16.47% MFU and 0.21% exposed wait. For C it is a
1,200-table run at 2.76 tables per second, 24.55% MFU and 0.18% wait.
Both ran on a single A100 with 24 physical CPU cores and 48 GiB of
host RAM. These trials preceded the [History metadata fix](parity-checks.md).
Use them to estimate service and training time, with the original
software version visible. They do not establish numerical equivalence
of the current inputs.

## Preserve all training positions

A stage can prepare the next window while the model trains on an earlier
one. It can only **consume** the next window after completing the previous
one, including the last optimizer updates for both specialists. The
[feeder](../../../scripts/graph_supply/relay.py) keeps grants and
ordering within each window. A checkpoint cursor at a window boundary
can resume with the remaining part of that chain. No chain straddles a
stage transition.

| Stage | Tables | Windows | Original chains | Three-window chains | Tables in final chain |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 49,057,200 | 1,227 | 409 | 409 | 97,200 |
| B | 822,400 | 343 | 343 | 115 | 1,600 |
| C | 120,400 | 101 | 101 | 34 | 1,600 |
| Total | 50,000,000 | 1,671 | 853 | 558 | |

I expanded the entire plan twice with the
[schedule auditor](../../../scripts/graph_supply_audit/curriculum.py).
The second pass used `--chain-width 3 --later-width 3`. Both files
matched byte for byte, including the sequence of window digests and
the summaries. The [hashes and counts](chain-check.csv) cover the
planned slots. They cannot establish exact replay of generated tensors
on another processor. The chains reduce the number of potential
refills. They do not increase the page limit.

## Select later windows before seeing their refusals

For each stage, partition the inventory into triples from its own first
window. Keep a short last block. Choose the initial block, the most
expensive aligned block under the [fixed estimate](window-pricing.md),
and the last block. Expensive means the largest sum over windows of
table count times the maximum of one and the relative per-table
increases in groups, cells and useful work. This criterion sees no
generated values, refusal outcomes or CPU times. The numbers below are
zero-based. The maximum row count and maximum width need not coincide.
The separate [full-width qualification](qualification.md) uses the
exact caps.

| Stage | Block | First index | Tables | Groups | Largest N | Largest F |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B | Initial | 1,227 | 7,200 | 554 | 24,967 | 512 |
| B | Heavy | 1,383 | 7,200 | 603 | 24,996 | 504 |
| B | Tail | 1,569 | 1,600 | 116 | 24,860 | 500 |
| C | Initial | 1,570 | 3,600 | 513 | 59,960 | 484 |
| C | Heavy | 1,663 | 3,600 | 531 | 59,961 | 482 |
| C | Tail | 1,669 | 1,600 | 226 | 59,824 | 478 |

The [CPU runner](../../../scripts/graph_supply_audit/later.py) checks
each planned window against the fixed 50M inventory before requesting
any rows. It uses three local generation workers and 16 staging pages.
The long stages use graph tasks only, even when individual tables have
fewer than 4,096 rows. Every successful slot represents a new fit. A
failed attempt stays in the corresponding proposal history and is
charged in the model. There is no parallel Equal-weight search.

## How to read the projected waits

1. Rebuild the recorded group schedule from the original A100 timing
   packet. Require a matching SHA-256, full proposal sequences and the
   actual number and time of optimizer inputs. Compare the simulated wait
   at those actual group times with the recorded wait.
2. Run the same queue with group duration set to useful work divided by
   the desired fraction of 312 TFLOP/s. Use the same rule for each new
   block. Keep all the local proposal durations in order. Never project
   a per-table service cost lower than that of the corresponding live
   trial. Repeat with all service times extended by 20%.
3. Use the larger of the simulated wait and the minimum implied by
   mean producer capacity. Allow one further percent of the final time
   for delays absent from the model. If the larger wait is `w` percent,
   the result is `1 + 0.99 × w` percent. Reject 5.00% or higher.
4. [Search](../../../scripts/graph_supply_audit/later_wait.py) producer
   counts in steps of four, from 16 for B and 12 for C through 60.
   Reserve four more physical cores. Test 16, 24, 32, 48 and 64 pages.
   Select the fewest producers passing all four traces for that stage
   and page count. When all fail, show the lowest estimated wait with
   a failed flag. Page capacity describes staging storage alone. Add
   the processes, filter scratch space, pinned transfers and model
   overhead before comparing with a host limit.

The original [fixed-size runner](../../../scripts/graph_supply/variable_pool.py)
permits at most **64 pages** in the later stages. Two further simulations
at 96 and 128 pages show what would happen with a deeper queue.
The [compact allocation](staging.md) now supports those depths for a
chain with a verified memory layout. The buffer report has separate columns for the wait
test (`wait_pass`), the implemented page range (`supported`) and
the conjunction (`viable`). An unsupported buffer cannot turn a
failed run into a pass. Software support alone gives no proof of
memory fit at a particular worker count.

| Pages | B staging | C staging | Within the fixed-size range |
| ---: | ---: | ---: | --- |
| 16 | 1.625 GiB | 3.750 GiB | Yes |
| 24 | 2.438 GiB | 5.625 GiB | Yes |
| 32 | 3.250 GiB | 7.500 GiB | Yes |
| 48 | 4.875 GiB | 11.250 GiB | Yes |
| 64 | 6.500 GiB | 15.000 GiB | Yes |
| 96 | 9.750 GiB | 22.500 GiB | No |
| 128 | 13.000 GiB | 30.000 GiB | No |

These are address-space allocations. The sampled proportional-set
size is a separate measurement. Sharing and partial page use can lower
physical usage. Workers, pinned copies and libraries also need memory.

## Three initial windows on the current routing path

These are local CPU timings with three generation workers in a shared
environment. A fresh address must still pass the original screen. The
calibrated demand clocks below use the original A100 traces. An
extrapolated clock tests the feeder at a desired consumption rate.
It does not measure a faster A100 model.

| Stage | Tables | Distinct graph fits | Rejected attempts | Overflow grants | Wall seconds | Sampled peak PSS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [B](b-initial-cpu-supply.csv) | 7,200 | 7,200 | 8,323 | 21 | 3,643.11 | 1.66 GiB |
| [C](c-initial-cpu-supply.csv) | 3,600 | 3,600 | 4,255 | 15 | 2,219.47 | 1.84 GiB |

The B trial also [reproduced](routing-replay.csv) a previous run before
the [routing fix](parity-checks.md). All 15,523 proposal decisions and
all 554 prepared batches matched by group. One refusal had a more
specific reason. The groups became ready in a different order.
Consequently these are identical batches, **not an identical optimizer
trajectory**. No warning or exception was printed in the two new runs.

### Replay the original 16-page configuration

Use the original 16 B or 12 C workers, retain the first three windows
and replay the calibrated service times. Only the last column multiplies
service times by 1.2. The table shows exposed waits before the separate
dispatch allowance. The first demand row for each stage uses the recorded
MFU on these new shapes, so the implied table rate can differ from the
original GPU run.

| Stage | Active MFU | Tables/s needed | Mean capacity | Exposed wait | With 20% slower production |
| --- | ---: | ---: | ---: | ---: | ---: |
| [B](guarded-b-original-initial.csv) | 16.47% | 8.15 | 10.57 | 4.50% | 6.63% |
| B | 30% | 14.86 | 10.57 | 31.66% | 42.89% |
| B | 50% | 24.76 | 10.57 | 58.81% | 65.67% |
| [C](guarded-c-original-initial.csv) | 24.55% | 3.10 | 6.51 | 0% | 0% |
| C | 30% | 3.79 | 6.51 | 0% | 0.30% |
| C | 50% | 6.32 | 6.51 | 8.31% | 19.92% |

A **positive average margin** can still allow long stalls, as for C at
50%. With a 16-page queue, the longest unfilled demand in that replay
lasted 19.3 seconds. Conversely, an insufficient average supply rate
cannot be fixed just by allocating extra pages.

For an initial comparison, take the worse result across the live trace
and these three newly generated windows, charge the greater of the
average shortfall and exposed waits, then charge a 1% dispatch allowance.
The [B sensitivity](guarded-b-sensitivity.csv) needs 24 workers with
64 pages for a 2.32% bound at the 30% clock. With 20% slower service it
needs 28 for a 4.71% bound. Even the best result at 50% misses 5%.
The [C sensitivity](guarded-c-sensitivity.csv) gives a 1.30% bound
at the 30% clock, 20% slower service, 12 workers and 16 pages.
These figures must be challenged against the heavy and final windows
and against the [new minority policy](balance.md).

## Completed baseline, including the heavy and final windows

The first, most costly planned and last aligned blocks used the original
long-stage binary policy. Three local processes ran in a shared Linux
environment. The times below sum the per-window elapsed times in each
block. The PSS peak is the highest sampled proportional set size. It is
not the maximum resident size of a Modal container. Every delivered
table required a distinct fit.

| Stage | Block | Tables | Refusals | Overflow grants | Wall s | Sampled peak GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| B | [First](b-initial-cpu-supply.csv) | 7,200 | 8,323 | 21 | 3,643.11 | 1.66 |
| B | [Heavy](b-heavy-cpu-supply.csv) | 7,200 | 8,328 | 22 | 3,471.97 | 1.84 |
| B | [Last](b-tail-cpu-supply.csv) | 1,600 | 2,073 | 12 | 607.65 | 1.40 |
| C | [First](c-initial-cpu-supply.csv) | 3,600 | 4,255 | 15 | 2,219.47 | 1.84 |
| C | [Heavy](c-heavy-cpu-supply.csv) | 3,600 | 4,312 | 13 | 2,949.95 | 2.81 |
| C | [Last](c-tail-cpu-supply.csv) | 1,600 | 1,860 | 8 | 1,339.15 | 1.70 |

Now use four inputs for each stage, combining these three local blocks
with the original live trace. Each row gives the least allocation
on the four-worker grid to pass, or the smallest loss on that grid if
none passed. The reported bounds include average supply limits and 1%
jitter. They simulate demand at a specified MFU. No transformer was
timed during the queue simulations.

| Stage, 64 pages | Target MFU | Extra producer time | Total cores | Highest modeled wait | Within 5% |
| --- | ---: | ---: | ---: | ---: | --- |
| [B](b-long-buffer.csv) | 30% | 0% | 28 | 2.32% | Yes |
| B | 30% | 20% | 32 | 4.71% | Yes |
| B | 50% | 0% | 56 | 10.65% | No |
| B | 50% | 20% | 64 | 16.59% | No |
| [C](c-long-buffer.csv) | 30% | 0% | 16 | 1.00% | Yes |
| C | 30% | 20% | 20 | 1.00% | Yes |
| C | 50% | 0% | 24 | 1.00% | Yes |
| C | 50% | 20% | 28 | 1.54% | Yes |

A 128-slot queue in the B simulation brings the 50% wait estimate
down to 1.00% at 48 cores, or 1.81% at 60 cores under slower production.
The original fixed-size storage policy ruled out those settings. The
[shape-aware allocation](staging.md) tests their memory requirements
separately. Never use a larger queue as a remedy for a sustained deficit
like the one in [Stage A](screen-supply.md).

## A long-tail CPU bottleneck

One 1,382-row task took 88.01 seconds locally. Its expectation-maximization
step made repeated calls to the distance kernel. The most expensive matrix
evaluated 1,382 × 3,903 distances over 1,952 coordinates at a noninteger
power. On that input, dividing the rows across two CPU slots shortened
the matrix call from [97.14](distance-single.jsonl) to
[55.66 seconds](distance-parallel.jsonl). Both calls returned identical
bytes. The complete proposal fell from 106.03 to 59.07 seconds in that
pair. The next proposal got slower even though its four expensive
matrices got faster. The negative control with no such matrices also
got slower, so the end-to-end comparison is sensitive to host load.

The [optional helper](../../../scripts/graph_supply/distances.py)
uses a shared limit across workers, including the cores reserved for
the learner and controller. A [three-proposal check](helpers-1.jsonl)
with one spare split five matrices. The three proposals took 65.50,
70.86 and 53.85 seconds. The helper is off by default. No forecast
credits this optimization.
