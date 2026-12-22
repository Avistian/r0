# When should the tables get bigger?

> This is the original sensitivity study. For the current choice use the
> [91 / 7 / 2 main plans](../../pretrain/README.md), which rebuild the
> entire shape inventory with new endpoints and a slower rise in each
> stage. The working feature cap remains 512.

**Test a late increase in A with 98.6% / 1% / 0.4% of training
tables in A / B / C. Hold production.** This puts 49.3 million tables
in A, 500,000 in B and 200,000 in C. For the larger pair the modeled
cost is $1,065.25. It leaves $184.75 under $1,250 at the assumed
speed, and only $16.17 if active throughput drops by 15%. A slower
ramp alone cannot make the observed 90 / 7 / 3 allocation affordable.
The strongest alternative to test at the same split holds A flat.
It saves another $67.33 and gives up the late exposure to larger A
tables. Neither proposal has trained.

## Spend less time on large shapes

Ordering the same 50 million input matrices from smallest to largest
does little to change their total arithmetic. The useful change is to
sample cheap shapes more often during the early part of each stage.
Keep the size distribution broad enough to see exceptions throughout.
The original caps are still 4,096, 25,000 and 60,000 rows, always up to
512 columns. The frozen generator roles stay fixed inside each stage.
Each 200 examples in A include 13 Equal-weight slots. B and C use graphs
only. A split change therefore also changes the overall share of each
family.

Let `u` be the fraction of a stage's variable-size tables already
applied. Under the original rising proposal, the mean height in A moves
from 575 toward 1,225 and the mean width from 25 toward 35. A quadratic
schedule asks for the old targets at `u²`. A cubic schedule asks for the
old targets at `u³`. For example, the mean row target halfway through A
is 900, 737.5 or 656.25 respectively. The endpoint stays fixed.

A budget calculation must preserve how rows, width, the specialist,
microbatch size and generation difficulty interact. Divide the rising
run into four periods per stage, moving each break to the closest
worker call boundary. If the measured period extended from `a` to `b`
as fractions of stage tables, assign it the following fractions of a new
stage. Round cumulative endpoints to 200 examples.

| Schedule | New share of this period |
| --- | --- |
| Linear | b − a |
| Quadratic | √b − √a |
| Cubic | ∛b − ∛a |

Use the measured joint mix inside each period. A production generator
would draw fresh inputs. This calculation never duplicates training
examples or changes the live rehearsal. The coarsening is deliberate.
A single cheap or delayed first window would receive a disproportionate
weight if we applied the inverse power separately to every window.

The **late A** alternative spends 90% of A on control-like shapes
(576 × 29 on average). It then spends 5%, 3% and 2% on the three later
rising periods (853 × 29, 1,004 × 31 and 1,181 × 34). B and C use the
quadratic rule. The **flat A** alternative keeps the control distribution
throughout A before that same B and C schedule. The last alternative uses
all three control distributions.

## Cost and exposure

The 15.31M and 56.10M columns count parameters in the classification
and regression specialists together. Only the relevant specialist
processes each table. Dollar figures below are **projections** for all
50 million tables. Late A and flat A both use quadratic B and C unless
all three stages are marked flat. The last three columns count tables.
Long and wide means at least 25,000 rows and at least 256 predictors.

| Schedule | A / B / C (%) | 15.31M | 56.10M | 56.10M at 85% speed | >25k | >50k | Long and wide |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Linear | 90 / 7 / 3 | $1,966.01 | $2,962.45 | $3,441.22 | 266,164 | 59,392 | 9,599 |
| Quadratic | 90 / 7 / 3 | $1,820.04 | $2,615.02 | $3,032.49 | 236,004 | 48,240 | 7,862 |
| Cubic | 90 / 7 / 3 | $1,754.68 | $2,455.86 | $2,845.24 | 221,520 | 43,346 | 7,105 |
| Late A | 90 / 7 / 3 | $1,734.48 | $2,324.29 | $2,691.77 | 236,004 | 48,240 | 7,862 |
| Late A | 98 / 1.6 / 0.4 | $884.00 | $1,121.39 | $1,298.67 | 31,616 | 6,599 | 1,221 |
| Late A | 98.5 / 1 / 0.5 | $865.38 | $1,092.08 | $1,264.96 | 39,473 | 8,201 | 1,476 |
| **Late A** | **98.6 / 1 / 0.4** | **$845.87** | **$1,065.25** | **$1,233.83** | **31,616** | **6,599** | **1,221** |
| Flat A | 98.6 / 1 / 0.4 | $830.14 | $997.93 | $1,154.78 | 31,616 | 6,599 | 1,221 |
| Flat A | 98.5 / 1 / 0.5 | $849.67 | $1,024.83 | $1,185.99 | 39,473 | 8,201 | 1,476 |
| Late A | 99 / 0.8 / 0.2 | $794.14 | $992.88 | $1,149.95 | 15,892 | 3,395 | 710 |
| Flat A | 99.5 / 0.4 / 0.1 | $733.34 | $860.67 | $995.81 | 8,032 | 1,796 | 455 |
| Flat A/B/C | 98.1144 / 1.6448 / 0.2408 | $847.15 | $1,035.80 | $1,196.44 | 21,636 | 4,407 | 701 |

Only two of 60 larger-pair projections fall below $900. None falls
below $810 or stays under $900 after the slowdown. Of the 26 that
fit $1,250, 18 still fit after the slowdown. With a 10% reserve, only
five can withstand the slowdown as well. If the $900 preference is
strict and we want a reserve, the small pair with late A at 99 / 0.8 /
0.2 is a cheaper test candidate. It cuts long practice nearly in half
again compared with the recommended split.

### Test whether the producer can sustain the proposed schedule

| Stage | Larger pair USD | Tables/s at 30% MFU | Ideal producer tables/s |
| --- | ---: | ---: | ---: |
| A | 848.31 | 388.4 | 135.8 |
| B | 102.16 | 17.2 | 50.0 |
| C | 114.78 | 4.1 | 35.9 |

The table rates refer to variable shapes. In A, even perfect balancing
of the measured CPU work yields only about 10.5% MFU at these shapes.
To sustain 30% at the same mean work per table, supply would have
to improve by about 2.86×. A replay with a faster learner and the
existing CPU ceiling costs $861.55. It cannot deliver 30% in A.
Measure end-to-end wait on one live container with the larger pair.
Timing individual generators in isolation would miss head-of-line
blocking and the cost of rejected proposals.

The split assigns 3,204,500 slots to Equal-weight and 46,795,500 to
Graph SCM under the frozen stage rules. At most four disjoint draws
per eligible fit can enter training. Always report the actual count of
fits, applied tables, duplicates and rejected attempts separately.

All cases put one 200-table block at exactly 60,000 × 512 inside C.
Even the two complete shape plans had zero examples with that exact
combination. Their resident boundary qualifications did reach it.
The rising run's variable shapes included 188 examples of at least
25,000 × 256, of which 48 reached at least 50,000 rows. The control
had 10 and zero respectively. When the goal is to support maximum
context, track the joint tail as well as mean rows and mean width.

Price the exact block separately using the [earlier live
measurement](../../graph-supply/gate-live.csv). It took 363.019 active
seconds to train on 30 maximum-size examples under a different optimizer.
At the rehearsal worker rate this is about $4.10 of active time for 200
examples. They displace 200 variable C examples. The count assumes a
separate balanced block with 135 classification and 65 regression
examples, five steps at target 64 with ordinary end flushing. Neither
this size nor this frequency has an established quality effect.

## How to reproduce the estimate

Use [periods.csv](periods.csv) and [ramp_budget.py](ramp_budget.py) with
the Python standard library. The output is a CSV of 60 scenarios. This
command needs no provider account, raw data or model weights.

```sh
cd docs/verification/rehearsal/rising
python ramp_budget.py periods.csv
```

[The aggregation](ramp_inputs.py) checks the source inventory, every
microbatch, both specialist clocks and the measured stage totals. The
private course builder also checks the job and billing receipts. The
compact inputs preserve the following accounting.

1. For the small model, scale actual active learner time by the number
   of new tables assigned to that period. This retains the observed
   input wait, including stalls. Scale the corresponding update counts
   for a sense of how many optimizer steps each period represents.
2. For the larger pair, replay each batch at its new memory limit and
   count the work again. Divide the ideal time at 312 TFLOP/s by the
   earlier variable-shape MFU of each stage, approximately 8.49%, 16.47%
   and 24.55%. These rates came from different jobs and optimizers.
3. For each period use the longer of that estimate and the measured
   producer CPU seconds per available producer. This assumes perfect
   overlap and packing with 61 producers in A and 60 in B and C. It
   cannot certify stall-free delivery.
4. Subtract the measured development waits from billed-worker time.
   Keep the other overhead at the observed stage rate per table,
   including the inline synthetic checks, setup and checkpoint saves.
   Assume local CPU scoring incurs zero additional provider fees.
5. Convert seconds using $0.00169196 per second for one A100, 64 CPU
   cores and 48 GiB of host memory under the experiment's rates. Use
   each source run's ratio of posted successful-job charges to modeled
   worker charges. No retries, billing revisions, new storage costs or
   extra review hosts are included.

The `larger` column is the estimate at earlier rates. For `slow`,
reduce effective active throughput by 15%, leaving other overhead fixed.
For `faster`, change model throughput to 30% MFU and keep the CPU limit.
The exact block still uses its own measured pace. A 10% reserve brings
the $1,250 and $900 ceilings down to $1,125 and $810 for planning.

## Quality needs a paired test

Relative to linear 90 / 7 / 3, the larger pair's estimated cost falls
64.0%. The number of examples above 25,000 rows falls 88.1% and long,
wide examples fall 87.3%. We can quantify training exposure. The change in
Skill remains unknown. The two measured 1M runs changed several controls at
once. The rising run had 188 long, wide examples against 10 for the
control. It also had lower regression Skill by 0.01561 on the original
panel. Its mean relative loss on the five 60k classification datasets
was 0.03149 lower. Those measurements cannot tell us what would happen
to regression at 60k or to any task at exactly 512 columns.

Start with late A versus flat A at the proposed split. Both arms have
the same planned long-table exposure. A third option, if more exposure
is needed, moves another 50,000 tables to C with flat A. That plan
costs $1,024.83 at earlier rates and $1,185.99 under stress. Check
whether earlier practice on larger A inputs is worth the lost C
examples before choosing a schedule.

For the next **short** experiment, freeze architecture, optimizer,
clipping, checks, generator mixture and the stage counts before examining
scores. Compare flat and delayed A targets using the same two
initializations and matched source addresses. The shapes will differ,
so input matrices cannot be identical. Hold the applied-table learning
rate clock and effective batch target fixed. Record actual update counts,
throughput, host and device memory, and the number of long and wide
inputs for each specialist.

Compare the task-balanced development loss, log loss, minority recall,
AUC and R² on the same splits. Check whether the loss gap changes as
more labels become available and show the five tasks reaching 60k
separately. A small panel cannot establish quality at 60,000 × 512.
Keep the generator recipe frozen. Both final reporting holdouts stay
sealed. Apply the existing numerical, validation and throughput gates
before spending on a full run. No plan in this exercise starts a job.
