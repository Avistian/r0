# A small share of fresh, learnable challenges

Suppose two binary tasks both give a learner high loss. On one, the labels
are mostly noise. On the other, a small forest finds a rule and the learner
misses it. Sampling by loss alone can spend extra updates on the noisy task.
The second case gives us something more specific to look for.

## Identify a weakness on CPU

Freeze a recent approved pair of specialists. Generate two disjoint sets of
synthetic problems in a reserved address range beyond the 45M inventory.
The first set fits a predictor of the gap between a forest and the frozen
model. The second checks that the rule works on new draws. Real benchmarks
have no role in either operation.

For each disposable problem, fit the reference forest on the support. Compare
its predictions and the learner's predictions with the same held-out synthetic
labels. Let *b* be the squared error of the support mean and *e* the error of
a predictor. Use the multiclass Brier score for classification and mean
squared error for regression. The score is *(b − e) / (b + e)*. A constant
reference with zero error supplies no usable signal. The diagnostic uses
squared regression error, while the development dashboard uses RMSE.

Compute a target from the forest score minus the learner score. Subtract
0.01, clip to [0, 0.25], then weight the result by a linear ramp from
zero at forest score 0.05 to full weight at 0.15. Fit a separate shallow
ensemble for binary, multiclass and regression. Its inputs describe only
the support, including how well a small forest predicts a held-out part
of that support. All live query labels stay hidden.

## Check the policy before training

In the second sample, compare the ordinary first admitted draw with the
choice for that same slot, including choices that exhausted the search.
Draw all candidates and finalize the choice before scoring either set of
query labels. Keep the family, task, requested class balance and shape fixed.

Use at least 2,000 pairs requested with at least 95% matched. Require a
positive lower endpoint on the paired 95% bootstrap interval for the
weighted gap gain. A forest score above 0.10 beating the learner by more
than 0.05 must also become more common. Check that the share with forest
score at least 0.05 stays level or increases and that the share already
solved by the learner above 0.90 stays level or decreases.

## Spend a bounded share of each window

For a 40,000-table window, nominate at most 3,000 eligible graph slots
before observing candidates. Leave Equal-weight slots unchanged. Stage A
uses 160–640 rows for nominations. Later stages use 400–1,024 rows.
Eligible widths run from 4 to 64 features. These ranges bound CPU work.
All larger shape commitments remain in the original schedule.

For each nominated slot, examine at most the first 384 labeled support rows.
Use the first two-thirds for a small forest and score on the last third.
Seek forest scores from 0.05 to 0.85 and a high predicted learner deficit.
Permit at most two additional draws after ordinary admission. If the third
ordinary candidate still misses, log the limit and use that ordinary
candidate subject to uniqueness. Every duplicate still requires a fresh
draw. Never propagate a selected graph to the next ordinary slot.

If two-thirds of nominations qualify, a full window contains 2,000 priority
tables, or 5%. This is a target. Report the actual count after each
specialist steps, including separately the number reaching the limit and
the number of redraws. Cross-check those counts against the durable input
journal. Keep the previous source and the policy digest with the run.

## What the evidence can establish

The paired experiment tests whether fresh draws contain more opportunities
to learn. It cannot establish that the trained learner improves. Check the
subsequent development curve, input wait, memory and cost separately.
Exposure changes within slots even though the family and shape totals stay
fixed. A causal estimate of downstream benefit needs a matched training
control from the same starting weights.

[CPU trial](../../../scripts/pretrain/calibrate.py) ·
[Qualification](../../../scripts/pretrain/curriculum_gate.py) ·
[Live choices](../../../scripts/graph_supply/adaptive_draws.py) ·
[Optimizer counts](../../../scripts/graph_supply/adaptive_audit.py)
