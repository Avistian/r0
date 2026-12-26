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
3. Center keys and values in FP32, round the residuals to BF16, and use
   the same native attention call. Add the value mean in FP32 before
   returning the usual BF16 output.

Compare the relative error and cosine of the entire parameter gradient.
Also compare predictions, Skill and R². A smaller norm alone could
indicate that the model lost its learning signal. On three CPU autocast
pairs, ordinary gradient norms were 2.55, 43.56 and 8.95. The centered
path gave 0.22, 1.01 and 1.15. The corresponding FP32 kernel references
were 0.18, 0.73 and 0.56. These diagnostics cannot establish the size of
the error on a GPU or the effect on future training quality.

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

## Scope and evidence

The [campaign policy](../../../scripts/pretrain/score_guard.py) enables
this path for metered packets starting at or beyond 12.33M. The earlier
packet starting at 12.29M keeps its original behavior throughout, even
when it passes 12.33M. The source revision and first eligible handoff
must pass the campaign release checks separately.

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
