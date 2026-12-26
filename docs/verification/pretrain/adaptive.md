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

For a 40,000-table window, the original rule nominates at most 3,000 graph slots
before observing candidates. Leave Equal-weight slots unchanged. The
original rule uses 160–640 rows in A and 400–1,024 rows in later stages.
Eligible widths run from 4 to 64 features. These ranges bound CPU work.
The optional loss rule below lets some nominations reach other shapes.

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

## Refresh the search at a sub-run boundary

Use the latest approved snapshot available during the preceding sub-run.
Preparation runs on CPU while the GPU trains. Each job gets a separate
decision that identifies its first table, stage, number of tables, model
checkpoint and evidence. A decision more than 1,080,000 tables behind the
new starting point expires. A checkpoint in flight cannot qualify a draw.

The extension uses two signals.

1. For each of the last sub-run's windows, compare the mean loss in a
   row and feature bucket with the mean across that specialist. Keep
   classification cross-entropy and regression pinball loss separate.
   Weight batch means by the number of tables. Clip relative deviations
   to ±50%, deduct one standard error across windows, then shrink small
   samples toward zero. A bucket needs at least six windows, twelve
   batches and 300 tables. Half the score on either axis can keep a
   recurring problem visible even when the joint estimate is noisy.
2. On CPU, compare fresh synthetic problems with the same shape, task
   and number of classes across the four graph sources and Equal-weight.
   Divide each measured loss by the sum of that loss and a support-based
   reference loss. Compare each graph source with its three peers. A
   positive excess needs at least eight complete comparisons and a forest
   Skill above 0.1 in at least one quarter of them. A high loss on
   unpredictable problems alone cannot win the search.

For example, the policy proposed for the 8.65M boundary had 27 windows.
Out of 1,080,000 slots, 64,800 stayed in the original nomination pool and
16,200 went to the loss rule. Of those, 5,401 were outside the usual
shape limits. All 70,200 Equal-weight slots retained their original draws.
These figures describe the schedule before testing candidate tables.

For each eligible graph slot, combine the joint shape weight, its
task-specific source weight and their interaction. Use a weighted draw
without replacement. Divide by the square root of the product of the
bucket population and an estimated cost. For a table with *n* rows and
*f* features the estimate is the largest of 1, *n*/640 and *nf*/24,576.
Cap the total cost at twice the number of available loss nominations.
Use at most one fifth of a batch, rounded up. This bounds extra work
without changing the original dimensions. The same support-only forest,
two-redraw limit and duplicate checks still apply to every nomination.

Measure actual traffic separately. One minibatch can contain binary
problems, multiclass problems and several generators. Its average loss
cannot identify which source struggled. The learner records detached
per-table losses beside the original scalar in a single readback. The
training loss, gradient and optimizer clocks are unchanged. Join each
value to its slot in the committed journal and verify it against the
independent worker trace. Keep ordinary, selected and search-limit
examples separate. Use only ordinary examples for the matched historical
source estimate to avoid rewarding last round's targeting.

Repeat the ordinary paired test and measure the proposed expansion on
a disjoint sample drawn from the actual directed slots. Check the combined
result at the planned four-to-one ratio. A positive gap means the forest
found more problems the frozen learner missed. It does not show that the
next learner will improve. Track the same held-out synthetic set and real
development panel across checkpoints. Keep both out of the selection rule.

[Shape and task estimates](../../../scripts/pretrain/loss_priority.py) ·
[Search budget](../../../scripts/graph_supply/pressure.py) ·
[Per-table audit](../../../scripts/pretrain/observations.py)

## Increase the search budget without changing the mix

The optional 10% policy keeps every earlier nomination and its role. In a
40,000-table window with full eligibility, 2,400 slots follow the original
rule and 600 follow the loss rule when that extension qualifies. The new
policy searches up to 1,000 more slots from the same window. The targeted
rule reserves at most 400 of those for existing small graph problems
that request a rare binary class. The rest come from other eligible
graph slots. A separate uniform extension can qualify independently. Both
use a separate random stream. No shape, family, class count, requested
balance, learner update or Equal-weight slot changes.

Run the synthetic comparison for the additional slots separately. Keep the
same support-only priority test and two-redraw limit. A search can still
end at its limit. For example, 4,000 nominations with 2,800 priority
matches give a 10% search rate and a 7% priority rate. Some of those 2,800
would already have matched on the first attempt. Report how many extra
matches the redraws produced, along with generator time, refusals and
distinct graphs. Only a separate learning comparison can establish the
effect on the model.

If a window has too few eligible rare slots, draw from the remaining
eligible small graph slots and report the realized rare count. If the
window runs out of eligible slots, leave that part of the allowance
unused. Keep the rare limit even in a window with few other slots.
This matters when very large tables become common. Record
the allocation, evidence digest and first training index in the policy
so that older checkpoints replay with their original search rules.
