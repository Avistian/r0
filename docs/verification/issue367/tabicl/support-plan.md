# Do extra labels help the same problem?

We observed a [larger context gain on longer development tables](context-training-results.md).
Those datasets might be different in other ways. Hold the problem,
the question rows and the model fixed. Change only how many labeled
rows are available. Does a model trained with varied context make
better use of extra labels than one trained with the same short
context every time?

This diagnostic was designed after observing the familiar-bank runs
and before measuring the extended synthetic panel. It cannot change
the mixture, training schedule or [replacement decision](scale-plan.md).
It uses no reporting data and introduces no optimizer steps.

## Preserve all original questions

Use the 168 [noisy synthetic tasks](control-panels.md#context-size-under-noise).
The task generator draws model parameters, support and questions from
separate random streams. Keep those three streams. Append three new
768-row blocks from independent child streams of the same seed. Reuse
the same mechanism, feature order, vocabulary, category effects, noise
law and classification thresholds. Thresholds depend only on the
original 192 labeled rows. Keep every earlier row ID and value. Verify
the ordered identities of all original tables and answers against the
previous panel before evaluating.

For each of 144 signal problems and 24 noise-only controls give the
model the first 192, 768, 1,536 or 3,072 labels and the same 128 questions.
Compare the same six mechanisms for binary, multiclass and regression.
Each cell contains eight draws. For classification these cover four
widths twice, once in each class-balance regime. Report the controls
separately. Do not select or reject any task by model performance.

## Hold inference fixed

Compare the two 10,000-update parents, both familiar Fixed and Varied
pairs and the released TabICLv2 parameters through the same r0 inference
path as the original synthetic stress check. Keep the 32-level packing
limit, model-specific weights, feature and label order, and temperature.
Make one prediction per question at each length. Average scores across
seeds without pooling predictions. Validate the first two released
measurements against the original checked scores. If the replacement
studies complete, apply the same diagnostic to each complete pair after
the main comparison is frozen.

Use summed multiclass Brier loss or regression RMSE. The original
768-label context standard deviation sets the common regression unit.
The primary score is (C − E) / (C + E), where E is model error and C
is the error of the constant estimated from the first 768 labels.
A fixed C keeps improvements in the baseline from changing the estimated
effect. It never enters prediction. Also retain the error of the
constant using each length's own labels for comparison to the original
panel. Give equal weight to mechanisms and tasks.

## Estimate the effect

The main contrast asks whether varying training context changes the
benefit of moving from 768 to 3,072 labels at prediction time. Within
each task, draw and seed, subtract Fixed's gain from Varied's. Keep both
seeds together. Report a paired 95% interval by sampling eight draws
with replacement inside each task and mechanism for 10,000 replicates
with seed 36709. The interval describes variation across these draws.
It omits training variance and uncertainty about the chosen mechanisms.

Report absolute scores, per-seed effects, losses on the null tasks,
the gap to released weights, and differences by length, task and
mechanism. The breakdowns and any later replacement comparisons are
exploratory. A model can improve with more information and still learn
less from it than another model. A positive synthetic result alone
does not establish an improvement on real tables.

See the [offline procedure](support-replay.md) for all commands.
A [separate intervention](support-categories.md) checks whether the
models benefit from identifying the rarer observed categories.
