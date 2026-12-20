# Which tables fit the budget?

The unit is **one training table used in a real update**. A refusal, an
unused speculative success, an extra view of the same rows and a warmup
example earn no credit. Divide the goal between the classifier and the
regressor. It is 50 million total, across all three stages. The 512-column
tests qualify the maximum shapes. They do not measure the cost of 50
million maximum-size tables.

## A reproducible sampling exercise

1. Start with the accepted 51-cell mix from #426. Preserve the integer
   source, class and balance counts described in [the method](method.md).
   Each 200-table block in Stage A has 187 graph and 13 Equal-weight slots.
   Use graph sources only in the two longer stages. A short table drawn
   during B or C is still part of that stage.
2. Draw table dimensions *independently* of the source and class within
   each specialist. Draw the row and feature counts from the distributions
   below. Do not resize a sampled table to fill memory. Sample the next
   group proportionally to the table probability divided by its allowable
   batch size. Otherwise small shapes with big batches appear too often.
   Begin at a random position in a size-biased group so even the beginning
   of a finite run has the intended table law. Shuffle the groups.
3. Draw each generator from a preassigned address. Advance on explicit
   refusal, keeping the required shape and role. A few small multiclass
   problems can take hundreds of proposals. For hard Equal-weight cases,
   try several addresses in parallel after four serial attempts. Keep the
   earliest accepted **index**, even when a later one finishes sooner.
   Record the time and outcome for every extra attempt.
4. Only a typed binary slot with the same shape and requested imbalance
   may use another draw from an existing graph. Draw at most four batches
   of disjoint rows from one fit, test each one independently, and end
   reuse on any refusal. A group never crosses the specialist boundary.
5. Train a ready batch while other workers finish slower batches. Enforce
   the complete planned inventory. Admission delay can change the order
   and the boundaries of gradient accumulation. Retain the realized order
   for replay. Dropping the slow tail would bias both throughput and the
   training distribution.

See the [shape distribution](../../../scripts/graph_supply/size_law.py),
[group sampler](../../../scripts/graph_supply/variable.py),
[ordered search](../../../scripts/graph_supply/speculative.py) and
[raw timing reconciliation](../../../scripts/graph_supply_audit/variable.py).

## Which denominator the mixture uses

Stage A has **3,188,718 Equal-weight tables** out of 49,057,200.
The share is exactly 6.5% there. B and C have none, so across all
50M tables the effective share is **6.377436%**, with 46,811,282 graph
tasks (93.622564%). The weights count each table once, regardless of its cells or FLOPs.
Requiring 6.5% globally while keeping B and C graph-only would need
61,282 more Equal-weight tables in A, taking A to about 6.625%.
That would change the frozen per-block quota and would need a new plan.
All figures here preserve the per-block rule.

## Width and height choices

Lognormal parameters below give the median and the standard deviation of
the natural logarithm. Intervals use a uniform draw in log space. Integer
widths are clipped to 1–512, with a 2-column floor for C128M6 in A. Rows retain their sampled integer count up to
each stage limit.

| Choice | Width distribution | Stage A heights |
| --- | --- | --- |
| M | 70% lognormal (32, 1.1), 30% from 8–512 | 55% from 64–2,048 and 45% from 1,024–4,096 |
| L | 85% lognormal (20, 0.9), 15% from 8–512 | 80% from 64–1,024 and 20% from 512–4,096 |
| C | 93% lognormal (16, 0.8), 7% from 8–512 | 2% from 64–256, 91% from 192–768 and 7% from 512–4,096 |
| C1024 | As in C | 2% from 64–256, 91% from 192–1,024 and 7% from 512–4,096 |
| C128 | As in C | 2% from 128–256, 91% from 192–1,024 and 7% from 512–4,096 |
| C128M6 | As in C with one-column mass moved to two | As in C128, including the [observation rule](observation.md) |
| D | 94% lognormal (14, 0.75), 6% from 8–512 | 2% from 64–256, 94% from 192–640 and 4% from 512–4,096 |

Use the C width distribution and log-uniform heights of 400–25,000
in B and 400–60,000 in C for the proposed campaign. Labeled support
is the larger of three quarters of the rows rounded down and the row
count minus 12,000. Generator calibration is capped separately at 4,096. The label C for the third
**width choice** is independent of the name of the last **training stage**.
The [exposure estimates](tails.csv) use the same stage counts for the original M, L, C
and D laws to isolate the distribution change. They come from integrating the
probabilities. The rarest joint event can easily be absent in a brief run.

A rejected shortcut assigned wider or smaller tables only to easier roles.
A histogram classifier could then infer binary versus multiclass from shape
alone at about 66% balanced accuracy on held-out schedules. Some schedules
had no eligible placement. With independent role allocation, the same
diagnostic on choice C obtained 50.02% on 213,344 held-out classification
slots from 320,000 tables. This tests that specific shortcut. It cannot
establish model quality, independence of all features or calibration. See
[the assignment counterexample](assignment-cues.csv) and [the new
control](shape-cues.csv).

The two independent [C1024](extended-cues.csv) and [C128](short-cues.csv)
checks repeat this exercise on 320,000 held-out tables per choice. For C128
the binary-versus-multiclass balanced accuracy is 50.15%. C128M6 keeps
the same intended role counts and short height distribution. Its
two-column minimum allows the conditional observation rule to retain a
driver while hiding some values in another column. On a separate
[C128M6 shape check](masked-shape-cues.csv), training the same rule on
320,000 scheduled tables and holding out another 320,000 gave 50.10%
balanced accuracy for binary versus multiclass among 213,344 held-out
classification slots. This test uses scheduled shapes only. The
[extreme-shape checks](windows.md) explain the proposed 128-row lower cutoff.
