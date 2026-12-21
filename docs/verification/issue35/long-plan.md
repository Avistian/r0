# Longer training on the frozen #367 draw

Recorded on 21 December 2026 before paid qualification. The
[small comparison](README.md) retained the TabICL-like control (A),
interleaving (B) and latent rows (C1). The goal is to see if the ordering
survives a larger model and more training on the same mixture. This
changes scale and duration together. The paired comparisons at medium
width isolate the layout. The change since the small screen cannot
establish the effect of training duration alone.

## Training and duration

- Use medium width for all three layouts with both seeds, 36701 and
  36702. Share every common opening tensor within each seed. Medium has
  width 80, eight heads, 64 column inducing points, two column blocks,
  two row blocks and eight ICL blocks. Keep both specialists separate.
  Use the same FP32 Muon updates, BF16 activations, clip limit, 1%
  warmup and cosine decay as the [successful repair](repair-plan.md).
- Start fresh. The small runs reached their cosine floor and use
  incompatible dimensions. Use the same 10,000 synthetic training
  tables, their pinned #367 schedules and four views per update.
  One full pass is 2,500 updates with one disjoint 768 + 256 view from
  each function. Target four passes, 10,000 updates per model.
- Qualify all six cells as a group. Use [the same hardware checks](plan.md)
  at 4,096 and 10,240 by 512 with each specialist. For every layout,
  time 64 updates after warmup on the frozen stream. Multiply seconds
  per update by the horizon and 1.15, then round up to segments of
  1,300 productive seconds. Sum those segments, double for two seeds,
  and allow one spare. If four passes do not fit, test three passes
  (7,500 updates) by the same rule. Stop if that also exceeds the cap.
- Limit additional gross reservations to $50. Freeze the previous
  $364.96679448 of reservations by hashing the four earlier ledgers.
  No unused budget carries forward. Reserve at most $1.29376056 per
  survey or $1.93327056 per segment, retaining charges for failed jobs.
  The A100 80 GB worker has four cores, 24 GiB host RAM, a 1,650 s
  training timeout, no automatic retries and a single-use lease.
  Resume only at an authenticated checkpoint with the same packet
  tree, survey, recipe, schedule and optimizer. Count any missing
  progress explicitly.

## Check for collapse without reusing training examples

The earlier label test used the fourth window of familiar tables.
Those windows now enter training. Instead use the separate balanced
validation panel already present in the frozen archive. It contains
32 binary, 32 multiclass and 32 regression tasks. Exclude every training
identity, source hash and payload hash. Verify the separate rank file
and monitor manifest both before submission and inside the worker.
Only the training cache is available to the training sampler.

Measure the effect of shuffling context labels and the spread of
predictions at step 1,500, halfway and at the end. Stop a run at halfway
if its median regression spread is below 0.001 of target spread. Use
the [same three final checks and thresholds](repair-plan.md) on all
32 examples of each task. Require both the worker's BF16 result and
an independent local FP32 check on the same weights. A missing or
failed final cell prevents a ranking.

## Comparison

Use the [same 48 local development datasets and task weights](plan.md),
with both training seeds paired within each dataset. Score opening,
halfway and final weights. The final checkpoint alone determines the
decision. Report paired 95% bootstrap intervals and a family adjustment
for the two remaining challengers. Require an average gain of at least
0.01, no task change below −0.02 and a 10,240 × 512 training and prediction
peak of at most 64 GiB. Keep configurations within 0.01 of the best
for follow-up. Check default minority recall and regression spread
separately. Do not select on the reporting panel or upload real data.

The development panel has informed prior design decisions. This is
a repeat on one mixture with more compute and an exploratory scale
comparison. Generalization to another mixture or held-out panel remains
an open question.
