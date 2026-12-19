# Do the models use the category identities hidden by the 32-level limit?

One of the [six mechanisms](support-plan.md) adds a random category
effect to a continuous signal. It has 192 possible levels, with a
skewed frequency distribution. We checked the inputs before running
this diagnostic. With 3,072 labels per task, all but four of the 3,072
query values across 24 tasks have examples in context. Yet the standard
input maps 1,287 known query values to a common fallback.

The [earlier vocabulary test](vocabulary.md) changed the number of
levels retained. This changes both the level identities and the
centering and scaling of that feature. To isolate whether the models
use the additional information, corrupt only the link from a question
to an otherwise pooled category. This experiment is exploratory.
It cannot affect training, the selected mixture or the replacement
decision.

The state names describe packing. Missing, unseen and pooled values
have different codes there. The standard rank transformer receives
the same neutral scalar for all three.

## Fix the input intervention before scoring

1. Use all 24 synthetic `rare` tasks, in order, at 3,072 labels with
   128 unchanged questions per task. The ordered identity digest is
   `ef27dd8c3a27a304a7e168a6f32081183d6f619a57e3d9d6353be5c5e994f9b3`.
   Use both starting models, the two familiar Fixed and two familiar
   Varied models, and the released weights through r0. Use the same
   weights and task mapping as in the length study.
2. Identify the only categorical feature with more than 32 observed
   levels. Rank its values by decreasing context frequency, then by
   token. Leave the first 32 intact. Shuffle only question cells
   whose level is known from context but outside that set. Draw one
   permutation in query order with NumPy's default generator seeded
   by [36710, task index, draw], with binary, multiclass and regression
   numbered 0, 1 and 2. Keep fixed points, labels, unknown values,
   other features and all row positions. Never shuffle the support.
3. Verify that every packed input tensor matches under the usual cap.
   Use the cap scores from the [nested diagnostic](support-plan.md).
   Uncap the vocabulary with the [existing inference path](check_retention.py).
   Retain all other transforms. Compare intact and shuffled predictions
   with the same model. Require identical codes outside the intervention,
   identical context normalization and unchanged predictions on rows
   whose inputs were untouched.
4. Check for actual usable information with a diagnostic that knows
   which feature carries the category signal. Predict using the mean
   or class fractions of that level's context labels, adding one
   observation at the overall context mean or class fractions.
   No model receives this information. Use this same rule under both
   inputs. This control ignores the continuous features.

## Interpret two different effects

Compute [the same bounded skill](support-plan.md#hold-inference-fixed)
on the entire 128 questions with the same 768-label baseline. Report
intact uncapped minus shuffled uncapped and intact uncapped minus
capped, in that order. The first asks whether revealing the correct
identity helps, conditional on keeping every code. The second asks
whether changing the input would actually pay off. An improvement
on one need not imply an improvement on the other.

Average skills across seeds within task and draw. Give all 24 tasks
equal weight. Resample eight whole draws within each task type 10,000
times with seed 36709 for descriptive 95% paired intervals. These
intervals condition on the trained weights, the mechanism and one
permutation per table. Neither the controls nor the intervals measure
the effect of changing how the model is trained. No development data
or reporting data enter this experiment.

As a sensitivity check, count how far predictions move on the
1,251 edited questions. For classification take total variation
distance between the two predicted distributions. For regression
take the absolute change in the predicted mean divided by the original
768-label standard deviation. Average over changed questions within
each table, then over draws and seeds. Report each task separately.
A model can respond to the change without benefiting from it.
Permuting identities changes the normalized frequency ranks as well.
The comparison cannot establish the model's internal lookup mechanism.
