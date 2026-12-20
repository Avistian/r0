# Pricing one schedule across the three stages

This is a **forecast for 50 million accepted training tables** across two
specialists. It is separate from the [paid test reservations](budget.md).
No projected run has been ordered. The MFU threshold is still an
[independent blocker](qualification.md).

## Start with the price of an observed step

Use an A100 80 GB at $0.000747/s, $0.0000131 per physical CPU core
per second and $0.00000222 per GiB-second of memory. Check the
[provider rates](https://modal.com/pricing) and
[resource rules](https://modal.com/docs/guide/resources) again before
using this forecast for a purchase. The calculations assume one
container with 48 GiB of host memory and enforced resource limits. They
include the A100, CPU and host memory during work, prefill and restarts.
Divide by 0.90 to leave 10% of the gross amount unallocated. The figures
exclude external storage, idle volumes and any applicable taxes. They
cannot determine a settled invoice.

Start from the [12,000-table linked trial](linked-summary.csv) for
Stage A and the two [long-stage trials](variable.csv). A shorter
training clock reduces the time available to produce the next batch.
For the standard price, retain at least the original 108.38 seconds of
training per 12,000 A inputs. Compare that with the elapsed time in a
[calibrated queue](screen-supply.md), including exposed wait. Also
compare with total producer time divided by the producer count. Charge
the largest of these times. Include a separate 1% dispatch allowance
in the simulated duration. The [queue calculations](queue-rates.csv)
include the measured pace and a faster warm scenario.

The [120,000-table run](long-screen-cpu-supply.csv) includes masking
and the support screen. Its calibrated CPU requirement is 51,047
worker seconds. For pricing I kept the independent 1.377× cost floor
from the [paired controls](queue-controls.csv) on the original trial.
That raises the modeled requirement to 55,137 seconds. In the nominal
case with 51 producers that leaves capacity for 111.0 tables/s. The
warm clock asks for 132.1. A longer queue cannot cure that deficit.

For **each window**, multiply the time of its reference trial by the
largest of four ratios, each measured against the same reference.
They compare requested tables, microbatches, cells and useful work.
This bills a window with unusually many small batches even when it has
few cells. Do not cancel its extra cost against a cheaper window of the
same length. The [earlier study](window-pricing.md) describes the
individual factors. The [first three-stage grid](queue-price.csv)
uses a single starting order for A and has yet to account for the long
queues. Use it as a control.

## Change how often workers restart

I generated the screened shape plan twice. The first run used three
consecutive A windows per pool. The second allowed twelve. The
[files match byte for byte](refill-plan.csv), including the counts
and group ordering in every one of the 1,671 planned windows. A has
102 full twelve-window chains and one final three-window chain.
Both B and C retain their triples. That reduces the total number of
pools from 558 to 252. A worker can start preparing a later window
while the learner finishes an earlier one. The learner flushes both
optimizers at the original boundary. Arrival order inside a window
can change on a fresh run, so replay uses additional receipts.

For pricing, pack whole chains into sessions lasting at most six
hours. The first chain of each session pays at least 180 s for startup.
Each additional chain in the session pays the greater of the original
gap between wall and training time, or the largest modeled prefill.
A longer chain may straddle a six-hour boundary if packed carelessly.
In that case the calculator starts another session **before** the
chain. At 54 cores and a 20% duration penalty, three-window refills
give 28 sessions. Twelve-window refills give 34 sessions. Despite the
extra six cold starts, the paid time for later fills falls from 16,911
seconds to 3,063. The net saving is $22.15.

## Test several starting orders

Only three actual 40,000-table CPU timings exist for this input rule.
[The replay](refill.py) cycles them in all three possible starting
positions at depths of three, six and twelve. Each repeated copy
represents a timing trace. No additional training inputs are claimed.
The [wait sensitivity](refill-wait.csv) separates input wait from the
clock used for billing. Retain the worst result at the requested depth
**and every shorter tested depth**. This charges all of A for a slow
final partial chain even if longer steady chains have less wait.

On 54 cores, rotating the three timings raised estimated wait at the
measured learner rate from 1.91% to at most 3.59%. On a twelve-window
replay the worst was 1.66%. The [spending calculation](refill-prices.csv)
still uses 3.59%. All costs below include the 10% reserve and exclude
the later stages.

| A cores | Producers | Wait at measured pace | Wait at warm pace | A cost | A cost at +20% duration |
| --- | ---: | ---: | ---: | ---: | ---: |
| 52 | 49 | 5.33% | 20.06% | $816 | $979 |
| 54 | 51 | 3.59% | 16.79% | $815 | $978 |
| 56 | 53 | 2.96% | 13.53% | $824 | $988 |
| 62 | 59 | 1.26% | 4.14% | $850 | $1,017 |
| 64 | 61 | 1.02% | 3.00% | $861 | $1,030 |

The [extra cores](added-cores.csv) above 56 assume linear scaling
beyond the linked host. No provider timing establishes that assumption.
At 64 cores with 20% slower production, the worst charged wait is 3.60%
but the warm result is 17.06%. Charging an additional 20% duration
penalty leaves $190 for both later stages, which is insufficient. These
two penalties deliberately test separate risks. The duration stress
does not slow down the demand clock to hide input wait.

The arithmetic check [reconstructs the 60 timing summaries and 90
prices](check_refills.py) from rounded clocks and the complete screened
inventory. It uses exact fractions for window charging and starts a
new session when the remaining seconds cannot fit the next chain.
It verifies the prices given the modeled clocks. It cannot certify
their transfer to a different machine.

## What if only one side slows down?

The preceding stress test deliberately keeps the original queue loss.
In a second calculation, change the learner interval **before** replaying
the producer events. Keep the 1% jitter allowance, all three starts and
all three refill depths. Each penalty changes the demand clock once.
The [39 scenarios](independent-clocks.csv) charge the original linked
timing as a lower bound, increase that bound by the learner penalty
and then include any larger producer cost. The [arithmetic check](check_clocks.py)
verifies every Stage A price and the zero-delay overlaps with the first
calculation. These are elapsed-time sensitivities for the same 49,057,200
Stage A positions.

| Cores | More producer time | More learner time | Wait at budget pace | Wait when warm | Stage A gross |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 54 | 0% | 0% | 3.59% | 16.79% | $815 |
| 54 | 0% | 10% | 2.30% | 8.61% | $884 |
| 54 | 0% | 20% | 1.36% | 3.50% | $954 |
| 54 | 20% | 0% | 17.33% | 30.66% | $949 |
| 54 | 20% | 20% | 3.77% | 16.79% | $979 |
| 64 | 20% | 0% | 3.60% | 17.06% | $884 |
| 64 | 20% | 20% | 1.48% | 3.51% | $1,036 |

Slowing both clocks can make an insufficient producer pool look
healthy. For instance, the 54-core wait rises from 3.77% to 17.33%
when the learner recovers its speed while production remains slow.
A 64-core allocation can address that case at the budget pace. It
needs separate evidence for the warm pace. Neither of those rates
represents the [30% MFU objective](screen-supply.md).

The simplest demonstration of feasibility would use the same host and
queue throughout each stage. A selection made **after** observing the
relative speeds is conditional on measuring those speeds early enough
to resize the next container. A cheaper host found for a slow learner
is not evidence that the slow learner improves cost on a fixed host.
The calculation never runs two hosts at once.
