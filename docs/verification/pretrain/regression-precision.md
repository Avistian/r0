# Checking regression attention in BF16

The regression gradient can grow while the average training loss looks
steady. In the 45M run, 50 of the 2,269 regression updates between 11.21M
and 12.29M tables hit the gradient limit. A sampled attention score in the
fourth in-context block exceeded 50,000 at update 95,000. The sampled score
alone cannot tell us whether the model learned a useful sharp lookup or
lost precision.

## Separate a numerical error from a hard task

Use the same weights, batch, targets and loss in all three passes. Keep
the projections and the attention inputs and outputs rounded to BF16.
Change only the arithmetic inside in-context attention.

1. Use an FP32 kernel with those rounded operands as the reference.
2. Measure the ordinary BF16 kernel.
3. Keep the native BF16 output. For the gradient, center keys and
   values in FP32, round the residuals to BF16, and run attention again.
   Add the value mean in FP32 and cast back to BF16.

Compare the relative error and cosine of the entire parameter gradient.
Also compare predictions, Skill and R². A smaller norm alone could
indicate that the model lost its learning signal. On three CPU autocast
pairs at 100,000 updates, ordinary gradient norms were 26.53, 33.65
and 84.79. The corresponding FP32 kernel references were 0.23, 1.51
and 1.14. These diagnostics cannot establish the size of the error on
a GPU or the effect on future training quality.

The first experiment centered both passes. It reduced the geometric
mean gradient error by 89% on those three pairs, but moved one pair's
predictions by 0.02063 on average. This missed the 0.020 limit. Keep
that failed result separate from the derivative experiment.

## Why subtracting the mean works

For each query, subtracting a common key vector shifts all scores by
the same scalar. Softmax cancels that shift. Since its weights sum to
one, the weighted average of centered values plus their mean equals the
original weighted average. In exact arithmetic these two operations
also preserve the derivatives. In finite precision, reducing the common
offset can make small differences easier to represent.

Compute each mean independently per table and head over support rows.
Share one FP32 cast across both gradient paths. No query enters a mean.
The [implementation](../../../src/r0/modules/model/lib/tabicl_attention.py)
keeps native scaled dot-product attention and stores no additional
full-size FP32 attention grid for backward.

The ordinary call runs without a gradient graph. On the second path,
subtracting a detached copy of its output creates a zero with the
derivative of that path. Adding this zero to the original activation
preserves subsequent inputs. The gradient approximates the analytic
derivative, and can still be inaccurate on very sharp attention.
Check every output, the entire parameter gradient and downstream
learning. The second call adds work. Measure its cost on the actual
learner, including peak memory and wall time.

## Scope and evidence

The [campaign policy](../../../scripts/pretrain/score_guard.py) enables
this path for metered packets starting at or beyond 12.33M. The earlier
packet starting at 12.29M keeps its original behavior throughout, even
when it passes 12.33M. A separately authorized second attempt for that
exact segment can also use the correction. The source revision and
first eligible handoff must pass the campaign release checks separately.

Only BF16 gradient-enabled training of the regression specialist uses
centering. Classification, inference, saved tensors, the optimizer
schedule, clipping, and the [attention guards](classifier-attention.md)
retain their original rules. Each regression update must account for one
BF16 query projection per microbatch in every in-context block. The host
checks the policy marker against the packet and the committed journal.
Monitor actual gradient alarms, input wait, memory, throughput, and
held-out regression performance at the next reviewed checkpoint.

[Numerical tests](../../../tests/model/test_context_precision.py) ·
[Campaign and journal tests](../../../tests/generation/test_pretrain_context_guard.py)
