# Common training repair before architecture selection

**Amendment on 20 December, before training a repaired model.** The
original [plan](plan.md) produced unusable regressors. On the first seed
each small model changed its mean regression error by less than 0.000002
under the [synthetic label intervention](diagnostic-plan.md). The user
requested a repair before a fair comparison. Exclude the whole initial
comparison from selection, including its classification leaders. Retain
that evidence for diagnosis. Spend the remaining portion of the same $50
on this repair before any larger-width study. Keep the #367 mixture fixed.

## Screen the repair on synthetic inputs only

Use the original small control, seed 36701, identical schedule, all four
tables per update, separate task specialists, 999 mean-pinball quantiles
and ten CE logits. No real data are available to these workers.
Compare two common recipes on the first 1,500 updates of a 5,000-step
schedule. Use the same input width, attention layout, precision, clip
limit, peak learning rate and explicit starting seed.

1. Restore the [#367 full FP32 Muon recipe](../../../scripts/mixture367/tabicl_optimization.py)
   on all parameters including vectors and combined QKV. Keep the original
   initialization. Restore the Muon cosine floor of 1e-7. The change covers
   the optimizer and its learning rate schedule together.
2. Keep the original fused AdamW and cosine schedule and multiply the
   attention and feed-forward residual output weights at initialization by
   0.1. Use the same change for both specialists. All weights remain trainable.

Test at step 1,500 on the 48 windows specified in the diagnostic plan.
Require all of the following, separately for binary, multiclass and regression.

| Metric | Binary and multiclass | Regression |
|---|---:|---:|
| Minimum reduction in mean error against context-only constant | .005 Brier | .05 standardized RMSE |
| Minimum increase in mean error after shuffling context labels | .005 Brier | .05 standardized RMSE |
| Minimum median spread across queries | .02 total variation | .10 query standard deviations |

Use #367 Muon if it passes to restore the known training recipe. Otherwise
use scaled initialization if it passes. If both fail, keep selection on hold
and investigate. Do not rank recipes using development scores.

## Matched retry

Requalify the selected common training method at 4,096 and 10,240 by
512 and check both specialist heads. Verify Flash and compiled forward
and backward dispatch. Require optimizer-specific execution evidence.
For Muon the evidence is the FP32 Muon profiler region and batched
matrix multiplies, with no fused AdamW claim. Keep the same method for
all four architectures and both seeds.

Fix the target at 5,000 updates per cell, two full passes and 20,000
views. This leaves two disjoint windows per table unused. The second
pass boundary matches the archived #367 midpoint. Before launch, charge
each architecture its measured seconds per update times 5,000 rounded
up in units of 1,300 productive seconds. Double for two seeds. Require
the total plus an interruption reservation to fit the remaining budget.
Never reclaim a failed booking. Use exact opening and midpoint weights.

Before comparing development results, repeat the label check on a second
48-table sample from the fourth window. Use NumPy permutation seed 35852,
excluding all 48 pilot tables. Require the same three gates in every task
for every architecture and seed. Report any failure. A collapsed cell
blocks the overall ranking. Keep the original development comparison rule
and 48 datasets, per-seed weights, intervals, memory and task-type limits.
The comparison remains exploratory because the previous version ran on this
development panel and exposed the regression problem. No held-out scores
are involved.
