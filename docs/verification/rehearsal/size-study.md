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
