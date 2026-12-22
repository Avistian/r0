# Is a flat or spiky training loss a problem?

The small model learned during stage A. Its progress slowed near the end. Those
are two different observations. At the same time we found a separate problem
with extreme regression targets. This lesson uses the actual stage A history.
The [full results](README.md) cover the longer stages and the decision about
scaling.

## First, separate the two tasks

For every completed learner microbatch, take the logged objective before the
optimizer step. Group the readings by specialist and interval. A microbatch
gets one vote in the median regardless of how many tables it contains. The
optimizer itself weights tables. The groups below use the cumulative number
of tables at the end of the microbatch.

| Tables processed | Classification batches | Median cross-entropy | Regression batches | Median pinball |
| --- | ---: | ---: | ---: | ---: |
| 1 through 50,000 | 273 | 1.03581 | 142 | 0.34853 |
| 650,001 through 890,000 | 1,229 | 0.45748 | 614 | 0.07897 |
| 890,001 through 981,200 | 478 | 0.45401 | 242 | 0.07660 |

The two objectives have different scales. Even within classification, guessing
uniformly on a binary problem costs about 0.69 in log loss. On a ten-class
problem it costs about 2.30. A chart connecting every successive batch can
jump sharply while both specialists are improving. Training batches also
contain new problems at each step. The medians above help with diagnosis.
Use the validation curve to compare predictions on identical inputs.

## Next, fix the questions and the grading rule

Reuse the same 48 local development datasets, both frozen splits and at most
4,096 context labels. The mean gives each task equal weight after dividing
each split's loss by the corresponding context-only baseline. Read the
[measurement protocol](protocol.md) for definitions and checks.

| Tables | Relative loss ↓ | Binary AUC ↑ | Multiclass AUC ↑ | Regression R² ↑ |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.518737 | 0.4597 | 0.5101 | −0.0075 |
| 650,000 | 0.523793 | 0.8075 | 0.9522 | 0.7180 |
| 890,000 | 0.514223 | 0.8102 | 0.9508 | 0.7315 |
| 981,200 | 0.513503 | 0.8090 | 0.9514 | 0.7330 |

The last 91,200 tables improved the aggregate loss ratio by about 0.00072.
Binary ranking slipped slightly and the other measures rose slightly. This is
a plateau in practical terms. A single training seed cannot say whether the
remaining difference will recur. Check the dataset resampling table in the
lesson before drawing conclusions about small changes.

Each specialist warmed up for about 1% of its stage allocation. Its learning
rate then fell on a cosine from 0.0008 to 0.0000001. At the end, even a useful
gradient makes a small update. A 50M run would still be early in A at this
point. Compare models at the same context ceiling and report both table count
and progress through the schedule. Do not copy the near-zero learning rate or
require the same end-of-stage score after one million tables in a longer run.

## Finally, inspect the largest loss directly

The [query diagnostic](../../../scripts/rehearsal/content.py) measures a target's
absolute distance from the support center in units of the support scale.
The support contains the labeled examples available to the learner. A query
can have a much larger value. Monitoring these distances does not feed query
labels back into generation, features, training eligibility or clipping.

For quantile level τ and residual u, pinball loss is τu for u ≥ 0 and
(τ − 1)u otherwise. The derivative with respect to the predicted quantile
has magnitude at most one away from the kink. A large residual can therefore
dominate the scalar loss without a corresponding explosion at the output.
The rest of the network can still amplify gradients. Inspect their measured
norms too.

As a check, set every predicted quantile to zero after support normalization.
Averaging over the symmetric quantile grid gives half the mean absolute
normalized query value. Compare this number with the observed batch loss.

| Cursor | Largest query distance | Measured pinball | Zero prediction | Gradient norm at step |
| ---: | ---: | ---: | ---: | ---: |
| 418,128 | 1.70 × 10²² | 2.0605674 × 10¹⁷ | 2.0605676 × 10¹⁷ | 0.190 |
| 397,163 | 1.98 × 10¹⁵ | 2.6425745 × 10¹⁰ | 2.6425748 × 10¹⁰ | 0.125 |

Both events occurred in an optimizer step. The first came from a 419 × 5
graph table. The other came from a 246 × 6 Equal-weight MLP table. The
observed prediction and the zero prediction incurred almost identical losses
on these extreme batches. Neither step had an exploding gradient.

Instrumentation began after 170,000 training tables. It covered 270,368
regression tables in 2,131 microbatches during the rest of A. Of these tables,
172 had at least one query distance above 1,000. They appeared in 161
microbatches. All 43 measured regression microbatches with pinball loss at
least one were in this group. Most batches containing an extreme target
still scored below one.

To reproduce the counts from private evidence, read the final stage A journal
once. Keep entries with `section == "update"`, false `classification` and
present `query_stats`. Sum `count` and `query_stats.over_1k` for denominators
and affected tables. Count entries with `query_stats.max_abs_z > 1000` for
affected microbatches. The step norm applies to the whole accumulated gradient.
The truncated live console alone cannot reproduce these counts.

## What the replay establishes

A local CPU check revisited the worst affected table in each of 59 flagged
batches between 170,001 and 530,000 tables. It used the recorded source
address, slot, class count, row count and width. Of the 59, 57 passed the
local generation checks. Of those, 55 still had a query distance above 1,000
and 51 matched the recorded maximum within 1%. Two were refused as
unpredictable, including the worst original example.

The training host was x86-64. The local CPU was Arm64. Only one reconstructed
feature matrix had the original digest. No replay matched the feature digest,
scale and maximum together. This selected sample shows a real reproducibility
risk. It cannot estimate a population mismatch rate or establish which
platform difference caused the disagreement. The training journals remain the
source of the measured values. Future diagnosis should retain a bounded set
of original synthetic examples on the generating host.

Before scaling, measure target tails by source under a pinned runtime, compare
the support-only normalization with robust alternatives and test them on fresh
synthetic tasks. Keep refused attempts visible. A query-derived eligibility
filter would change the distribution and could select easy tasks. It was never
used to suppress these training events.
