# Do we need more large tables, or do we need them later?

These are two different experiments. Change the shape mix to test **coverage**.
Reorder a fixed mix to test **curriculum**. The rehearsal is still the measured
control. All other schedules on this page are offline calculations. No model
has been trained on them.

## Count the tables the model actually sees

Take the 35 seeded windows in the [protocol](protocol.md). Each group with batch
size 100 contributes 100 observations to the distribution. Giving every batch
one vote would overcount expensive shapes. Giving every cell one vote answers a
different question about volume. The 512-column maximum is a limit, with no
guarantee of large numbers of 512-column draws.

The [height projection](../../../scripts/rehearsal/height.py) preserves the
shortest tenth of each stage, including ties. For each remaining distinct
height, compute its table-weighted midrank q in the remaining distribution.
Map q to q + βq(1 − q) between the preserved cutoff and stage ceiling. For
−1 ≤ β ≤ 1 this is monotone. Round to integer rows and never shrink a table.
Solve for β by bisection. Reject unattainable targets. Keep each slot, width,
source role and specialist. Split groups at the new microbatch capacity,
charge actual tiles and check each possible one-to-three-window page layout.

| Stage | Tables | Mean rows now | Proposed mean rows | Threshold | Tables above now | Tables above proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 981,200 | 576 | 2,000 | 2,048 | 22,705 | 481,500 |
| B | 16,400 | 5,629 | 12,500 | 10,000 | 3,360 | 9,903 |
| C | 2,400 | 11,998 | 35,000 | 25,000 | 428 | 1,641 |

The [projection](height.csv) raises C examples over 50,000 rows from 84 to
822. Only 21 C examples reach both 25,000 rows and 256 columns, up from 10.
A tall-only intervention still needs separate checks for very wide tables.
A different number of rows can change generator acceptance, observations,
draw reuse, target difficulty and memory pressure. Passing a staging calculation
gives no guarantee of admission, training stability or GPU throughput.

## Isolate timing while retaining diversity

Use the [ordering experiment](../../../scripts/rehearsal/ramp.py) on each
inventory separately. The two arms within a pair contain identical proposed
groups, including source addresses and shapes. For each specialist, pack
consecutive microbatches to its accumulation target and flush the remainder at
the original window end. Move whole proposed updates. Keep the two specialist
clocks separate. For a live experiment, freeze training inputs before changing
their order and compare the actual content digests. Both arms would need to
honor the same update blocks even when parallel workers finish out of order.

- **Shuffled** assigns each update an independent random time.
- **Gradual** ranks each update by its table-weighted mean height and mean
  width. Give both percentile ranks equal weight, add uniform jitter in
  [−0.15, 0.15], and rank again with table weights. With probability 0.35,
  use an independent random time instead. This keeps small and large inputs
  throughout the stage. Re-shuffle the final 40% of times in both arms. The
  last part of the cosine should consolidate exposure to the larger shapes.

The [phase totals](ramp.csv) assign each whole update by the midpoint of its
specialist's cumulative table share. A large update can cross a cut. Within
each stage and inventory, verify distinct order hashes, a shared inventory
hash, equal step counts, table counts, task totals, feature cells and scheduled
dense matmul FLOPs. The proposed update grouping is deterministic. The live
control uses a ready queue, so its observed step count can differ.

| Population | Stage | First 30% | Next 30% | Last 40% | Share of modeled work in last 40% |
| --- | --- | ---: | ---: | ---: | ---: |
| Current | A | 414 × 19 | 563 × 26 | 708 × 40 | 55.4% |
| Current | B | 3,567 × 19 | 5,054 × 27 | 7,618 × 36 | 58.8% |
| Current | C | 9,905 × 26 | 10,440 × 30 | 14,679 × 38 | 52.6% |
| Taller | A | 1,408 × 19 | 1,953 × 25 | 2,479 × 40 | 55.3% |
| Taller | B | 8,662 × 22 | 12,877 × 26 | 15,113 × 35 | 51.9% |
| Taller | C | 26,352 × 19 | 30,861 × 32 | 44,516 × 42 | 55.2% |

These are phase averages. Width eases back when the next stage raises the row
ceiling. A continuous increase in both dimensions across boundaries would
require changing the width distribution too. Reordering cannot add wide
examples. The small C stage is especially noisy. With the taller inventory
only two tables in its early phase are at least 128 columns wide.

## Compute and decision rule

For the proposed 50M allocation, multiply the stage-specific FLOPs per table
by 49,057,200, 822,400 and 120,400 respectively. Divide by the 312 TFLOP/s
dense BF16 reference and multiply by the assumed per-second worker cost.
The result divided by the worker budget is the required end-to-end MFU.
Use whole worker seconds, including waiting, startup and validation. The
[rate assumption](../../../scripts/rehearsal/budget.py) is $0.00169196/s for
one A100 80 GB, 64 CPU cores and 48 GiB RAM. See [Modal pricing](https://modal.com/pricing).
These scenarios exclude non-worker costs and failed attempts.

| Model size | Population | Required at $900 | Required at $1,250 |
| --- | --- | ---: | ---: |
| Medium | Current | 3.45% | 2.49% |
| Medium | Taller | 14.47% | 10.42% |
| Paper | Current | 11.01% | 7.92% |
| Paper | Taller | 43.18% | 31.09% |

At 30% end-to-end MFU, the taller paper-size scenario alone would cost about
$1,296. A faster learner makes CPU pressure more important. Measure the live
feeder before committing to that plan.

Start with a short, paired test of order on the current inventory. Compare
at equal table counts and also equal FLOPs and dollars. Log learning rate,
input stalls, refusals, validation skill and loss by task and shape. Keep
the existing numerical and promotion gates. Require improvement across paired
seeds at the larger contexts without sacrificing the small ones. The fixed
local panel monitors transfer only. Leave the final reporting sets sealed.
Test the taller inventory separately if measured cost allows.

## Reproduce the offline arithmetic

Use a fresh output directory from the project root with the project environment
active. These commands do not call the training provider.

```bash
export PYTHONPATH=src:scripts:scripts/mixture366:scripts/mixture367
mkdir -p outputs/size-study
python -m rehearsal.height --out outputs/size-study/height.csv
python -m rehearsal.ramp --out outputs/size-study/ramp.csv
cmp outputs/size-study/height.csv docs/verification/rehearsal/height.csv
cmp outputs/size-study/ramp.csv docs/verification/rehearsal/ramp.csv
```

## An alternative with rising averages across both transitions

The [width variant](../../../scripts/rehearsal/width.py) starts from the taller
inventory. Stage A stays as above. Independently keep each projected B and C
microbatch unchanged with probability one quarter. Otherwise add a uniformly
jittered increment, multiplied by (512 − current width) / 512 and rounded.
The increment before tapering ranges from 10 to 70 predictors in B and 20
to 140 in C. Recheck real batch capacity and divide the original group if
necessary. Keep the same source slots, tasks and row counts. This alternative
changes the aggregate width mix and therefore needs its own shuffled control.

| Stage | First 30% | Next 30% | Last 40% | Mean predictors for the stage |
| --- | ---: | ---: | ---: | ---: |
| A | 1,408 × 18.6 | 1,953 × 25.5 | 2,479 × 39.8 | 29.1 |
| B | 8,475 × 45.4 | 12,547 × 58.2 | 15,495 × 67.6 | 58.1 |
| C | 25,943 × 74.8 | 34,461 × 80.8 | 42,298 × 90.7 | 82.9 |

These are [nine increasing phase means](ascending.csv) on one fixed seed.
The [new distribution](width.csv) has 24 tables with both at least 25,000
rows and 256 predictors. At 30% end-to-end MFU the paper model would require
about $1,348 of worker time. The $1,250 scenario needs 32.35% and the $900
scenario needs 44.92%. Small microbatches and more difficult generator
admissions could increase wall time substantially. No such rates have been
established by this arithmetic.

The experiment does not authorize any runs. Build the interactive comparison
from the repository root using the same environment as above.

```bash
python -m rehearsal.width --out outputs/size-study/wider
cmp outputs/size-study/wider/width.csv docs/verification/rehearsal/width.csv
cmp outputs/size-study/wider/ascending.csv docs/verification/rehearsal/ascending.csv
python docs/verification/rehearsal/size_study.py outputs/size-study/SizeStudy.html
```

The page checks each order against the independent stage totals, then shows
coverage and the implied worker cost for any selected MFU. Changing order alone
cannot change the modeled total. Measuring the additional cost of enforcing
that order on the live queue is part of the future experiment.

## Separate the number of large-stage tables from their size

Move tables from A to B or C while holding all the conditional size laws
fixed. This changes the fraction of optimization devoted to long contexts.
Increasing B alone cannot add examples with more than 25,000 rows. Moving
more training into C can. A third variable is the probability of choosing the
larger size law *within* each stage. The calculator interpolates expected work
and counts in table units. It never interpolates individual shapes.

For example, consider 48.5M, 1.25M and 250k tables across A, B and C. Assign
25% of each stage to the taller and wider distribution. The expected means are
932, 7,347 and 17,749 rows. Ordering those tables progressively would be a
separate intervention. A live sampler must correct for capacity and preserve
the source quotas in each stage. Real transfers must still be measured.

| A / B / C by tables (%) | Larger share | Over 25k | At least 25k × 256 | Worker MFU for $1,250 | Worker MFU for $900 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 98.1144 / 1.6448 / 0.2408 | 0% | 21,471 | 502 | 7.92% | 11.01% |
| 97 / 2.5 / 0.5 | 0% | 44,583 | 1,042 | 10.25% | 14.24% |
| 97 / 2.5 / 0.5 | 25% | 76,172 | 1,406 | 18.18% | 25.25% |
| 97 / 2.5 / 0.5 | 100% | 170,938 | 2,500 | 41.95% | 58.26% |
| 90.91 / 7.27 / 1.82 | 0% | 162,105 | 3,788 | 22.59% | 31.37% |
| 90 / 7 / 3 | 0% | 264,782 | 3,150 | 29.19% | 40.54% |
| 90 / 7 / 3 | 100% | 1,025,625 | 15,000 | 120.86% | 167.86% |

The 90 / 7 / 3 row at current sizes uses all 50M positions in the
[seeded schedule](followup/inventory-50.csv). This replaces a preliminary
projection of 267,500 over 25k and 6,250 long and wide. The original 1M
control had only ten long and wide positions, so its estimate of that tail
was particularly uncertain. The worker cost at 30% end-to-end MFU changes
from $1,182 to $1,216. This calculation covers shapes only.

These projections use the r0 paper-size model. Within each stage multiply
planned tables by the 1M design's work per table. Sum the products and divide
by 312 trillion FLOPs per second, then multiply by the modeled worker price.
Divide this full-utilization cost by the budget for the required end-to-end MFU.
Each tail estimate scales a small observed design count. The widest cells have
substantial sampling error. Recalculate from the final scheduled inventory
before using these figures for a real allocation.

The 90.91% row uses the [published proportions](learning-rate.md) rounded to
blocks of 200. It changes neither the r0 architecture nor its shape laws.
The next candidate is **90 / 7 / 3**. Start with unchanged conditional
sizes to isolate the allocation. That gives 900,000, 70,000 and 30,000 in
a 1M design, or 45M, 3.5M and 1.5M at production scale. Combining this
allocation with the full size increase would require more than the A100’s
theoretical dense peak even at $1,250. Test the order separately. The [measured
speed limit](../graph-supply/qualification.md) makes any budget claim
conditional on more throughput.
