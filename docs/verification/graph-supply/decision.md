# Can we afford the 50M-table schedule?

**Keep the full run on hold.** The proposed size distribution can fit
$1,250 at the measured learner pace. There is no comfortable margin if
a run takes ten percent longer, and a 20% duration increase exceeds the
cap on the same hosts. The lowest cost among the nominal candidates
that passed the wait check was $1,100. No candidate met the $900 preference.
The real [A100 qualification](qualification.md) missed the MFU requirement.

Open the [interactive budget comparison](training-budget.html) to
change the spend cap, producer speed, allocation rule and duration.
Each value comes from a row in the [combined scenarios](packed-combined-hosts.csv).

## What was counted

Every example is a synthetic training table with a supervised task.
There are 49,057,200 positions in A, 822,400 in B and 120,400 in C.
Stage A uses 93.5% graph and 6.5% Equal-weight positions. B and C
use only graphs. The totals cover both task specialists together.
Extrapolating the [120,000-table sample](screen-supply.md) gives
38,167,812 distinct delivered graph fits, 8,643,470 additional disjoint
draws and 3,188,718 Equal-weight tables. Only the last count is fixed.
No graph supplies more than four tables.

This answer depends heavily on [the size distribution](height.md).
Only 421,876 positions exceed 4,096 rows, 21,029 exceed 25,000 and
1,498 have width 512. The 50M total cannot be applied to 50M full-size
tables. Validate short-context transfer and later long-context quality
before accepting this distribution for a real pretraining campaign.

## Where the old estimate broke

The original long stages produced roughly 30% of typed binary tasks
in the desired minority range, against a 56.95% target. The
[corrected experiment](balance.md) reaches the target in both stages.
Rejections consume 62.45% of summed worker wall time across these
trials. In one B group, a 6,558 × 318 rare task needed 32 proposals
and about 223 worker seconds. A queue can empty while just one slot
holds up the end of a window.

The [older host choice](balanced-combined-hosts.csv) used 54, 20 and
16 physical cores. The revised estimates of charged wait are 3.59%,
53.00% and 21.21% respectively. Even the best B wait among the tested
[48-slot](b-balanced-48-scaling.csv) and [64-slot](b-balanced-64-scaling.csv)
choices was 10.88%. Opening more work without increasing the byte
ceiling requires a [shape-aware staging layout](staging.md).

## One container at a time

Price one A100 80 GB, a 48 GiB host allocation and the physical cores
listed below. Require the projected wait to stay strictly below 5% for
every stage and for the faster warm Stage A learner. Among the tested
sizes, choose the cheapest at those speeds. This gives the following
[fixed allocation](packed-combined-hosts.csv) at nominal service time.

| Stage | Physical cores | Producer workers | Queue slots | Charged wait | Gross forecast |
| --- | ---: | ---: | ---: | ---: | ---: |
| [A](refill-prices.csv) | 62 | 59 | 96 | 1.26% at budget pace, 4.14% warm | $850.00 |
| [B](b-packed-128-scaling.csv) | 56 | 52 | 128 | 4.97% | $217.34 |
| [C](c-packed-96-scaling.csv) | 20 | 16 | 96 | 2.17% | $67.02 |

Use unrounded prices for the total. The [calculation](schedule-cost.md)
charges cold starts, refills, CPU, GPU and host memory, with 10% of the
gross amount left in reserve. It assumes whole chains fit within six-hour
sessions. A chain contains at most twelve A windows or three B or C
windows. It excludes external storage, idle volumes and taxes. Pricing
is conditional on the [resource rates](https://modal.com/pricing)
and [physical CPU allocation](https://modal.com/docs/guide/resources).
Projecting A above 56 cores assumes scaling beyond the linked A100 run.
The price does not credit the [multiple-draw experiment](draws.md)
or the new dispatch order.

| Duration increase | Same allocation and wait | Margin at $1,250 | If the learner alone slows and we resize |
| --- | ---: | ---: | ---: |
| 0% | $1,134.35 | $115.65 | $1,134.35 |
| 10% | $1,245.15 | $4.85 | $1,197.86 |
| 20% | $1,356.07 | −$106.07 | $1,245.07 |

The last column changes the learner clock before simulating supply.
It assumes measured speed is available in time to change the next
allocation. The selected hosts at +20% are 52 / 40 / 18 cores. This
case saves money only because it permits fewer CPU workers. If the
producers take 20% longer while the learner stays fast, no tested
allocation passes all three wait checks. Slowing both sides by 20%
costs $1,366.02 with the warm constraint. A fit at the nominal pace
does not underwrite either scenario.

## How to read the files

1. [Rebuild the shape inventories and receipts](reproduce-training.md).
   The [continuous CPU runs](routing-coverage.csv) document the earlier
   long-stage population. Four corrected blocks were recovered by slot.
   Keep the two sources separate.
2. [Check both clocks](capacity.py). In the combined files, `fixed`
   keeps wait unchanged and charges the duration increase. `separate`
   simulates the slower learner. `budget` retains measured producer
   service and `cpu20` multiplies it by 1.2. `reference` reports the
   old hosts even when they fail. `paced` tests the budget clock and
   `both` also requires the warm A clock. A blank choice means no host
   passed the timing constraint. A false feasibility cell can also
   mean that the accepted time exceeds the price limit.
3. [Check the packed plans](packed_hosts.py). Every selected chain and
   the measured controls must fit the original 64-page byte ceiling.
   The 96- and 128-slot replays keep the same jobs. The independent
   arithmetic checks 1,152 long-stage price and wait settings across
   the four queue depths. Repeated clocks do not create new tables.
4. [Test the requested GPU consumption rates](priority-cost.csv).
   Giving rare B tasks at least 96 columns wide priority in the open
   queue reduces the modeled 56-core wait from 4.97% to 2.04%. With
   20% slower production this still reaches 6.33%. At 30% MFU and 64
   cores B still shows 17.59% wait. At 50% the heavy demand also hits
   a sustained service limit. [C with 128 slots](packed-c-targets.csv)
   models 3.27% wait at 50% demand on 48 cores at ordinary producer
   speed. [A](screen-supply.md) needs about 425 tables/s at 30% MFU
   against about 143/s projected from the screened sample on 61 workers.

## Conditions for another run

First isolate the attention and row-block kernels on identical inputs
and count useful operations only. Recheck exact prediction and gradient
behavior after every kernel change. Test the final batch and data
policies together on a bounded live host before extrapolating them.
Keep the [validation and restart checks](stability.md) at every stage.
Reforecast using actual costs and remaining inputs after each checkpoint.
Stop if projected cost exceeds the remaining amount, if learning becomes
unstable or if a stage lacks its validation and recovery evidence.

The tests reserved **$324.97814160** cumulatively against a **$325**
limit, including **$74.99328816** in A100 test reservations. There is
no remaining budget for another measured qualification. The $1,250
training ceiling is a planning input. No full training run was launched
and no settled bill was retrieved.
