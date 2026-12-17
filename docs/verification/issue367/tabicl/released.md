# How well does the released TabICLv2 work on these inputs?

**The pretrained model beats a constant on every development dataset and
the diagnostic boosted tree on 46 of 48.** This gives us a working
single-predictor reference for new training runs. The best earlier small
transformer in the [encoding study](encoding_study.py) trails it by
about 0.20 skill points on each of two seeds.

[Verified scores](released-reference.json) ·
[Loss and gradient comparisons](loss-conformance.json) ·
[Forward and backward checks](backbone-conformance.json) ·
[Checks with active gates](backbone-perturbed.json)

## Same inputs, different training histories

| Predictor | Binary, 29 | Multiclass, 7 | Regression, 12 | Task mean |
|---|---:|---:|---:|---:|
| Context constant | 0 | 0 | 0 | 0 |
| Small r0 with symmetric readout and paired features, seed 36701 | .124 | .350 | .222 | .232 |
| Same recipe, seed 36702 | .121 | .350 | .221 | .230 |
| Diagnostic boosted tree | .191 | .557 | .390 | .379 |
| Released TabICLv2, single view | .243 | .615 | .439 | .432 |

Each model predicts the same 40,837 queries. The task columns average
dataset-level skill, `(constant error − model error) / (constant error + model error)`.
Positive means better than a prediction based on the context labels alone.
Error is Brier score for classification and RMSE for regression. The task
mean weights all three task types equally. Skill is neither accuracy nor
a percentage reduction in error. A score of one denotes perfect predictions
when the baseline error is positive.

The paired mean gain over the tree is **0.0531**. A 95% bootstrap interval
resampling datasets within each task is **[0.0386, 0.0698]** on this
development panel. The interval quantifies variation across tables.
It does not include uncertainty from pretraining seeds or panel selection.
The tree groups rare categories on six datasets. On the other 42, the
released model wins 41. The frozen primary result remains unavailable.
The 48 datasets influenced development and cannot establish general
superiority. No Mitra checkpoint was evaluated.

Classification accuracy averaged 87.62% on binary and 90.88% on multiclass
datasets. Mean log losses were 0.288 and 0.266. The regressor's central 90%
interval covered 90.33% of targets on a dataset-weighted basis.

## What was held constant

- Use local #367 development inputs, the same source and episode digests,
  and identical query identities, order, and class vocabulary. Check each
  private prediction file against its SHA-256, reload the data, recompute
  the scores and compare to the saved report. The query labels stay in
  the evaluator.
- Use the published [classifier and regressor weights](https://huggingface.co/jingang/TabICL/tree/4dcd344ece2c00be9e831fdd35bed57b5ad83e19)
  in an isolated [TabICL 2.2.1](https://pypi.org/project/tabicl/2.2.1/)
  environment. One estimator, one input view, no feature or class
  permutations, no test-time fitting of model parameters. Use the
  package's context preprocessing and temperature 0.9. The r0 models use
  their own preprocessing and temperature 1. This measures the difference
  between predictors including preprocessing and training history. It
  cannot isolate the effect of architecture alone.
- Keep the released weights, local data and per-query files out of the
  repository and the GPU training path. The offline scripts explicitly
  disable upstream downloads and reject Python network operations.

## Does the local architecture reproduce the intended computations?

[check_backbone.py](check_backbone.py) transfers freshly seeded r0 weights
into new upstream modules. It checks outputs and every trainable gradient
on the same post-preprocessing tensors. A second run perturbs attention
gates, normalization parameters and biases. Both task heads and the full
model width are covered. This tests the forward equations independently of
any released weights.

[check_objective.py](check_objective.py) calls the installed trainer's
`run_micro_batch` on two-, four- and ten-class fixtures and a regression
fixture at two model sizes. The maximum absolute gradient difference
over all eight checks was below 5.4e-7. The check replaces only the unused
scheduler import with a function that would fail on invocation. It does
not compare optimizer steps, data-generation code or mixed precision.

For the longer fresh runs, the classifier trains on all ten logits and
restricts inference to the episode's classes. Regression averages all
999 pinball losses. The optimizer treats the three attention projections
as a single matrix, reshapes vectors into columns and includes the learned
tokens, embeddings and heads. PyTorch Muon and the upstream implementation
have different numerical details. Data, batch size, context fraction and
training duration also differ from the published pretraining.

## Does r0 reproduce the working predictor?

For [one offline inference check](released-path.json), load the release
directly into the r0 classifier and regressor in memory. Verify all keys,
shapes and rotary frequencies, split the attention projections, freeze
the parameters and use the same local development panel. The maximum
absolute raw difference on four common tensor fixtures is 0.0000194.
The development pass includes each predictor's input processing.

| Same two released checkpoints | Binary | Multiclass | Regression | Task mean |
|---|---:|---:|---:|---:|
| Official single view | .24284 | .61500 | .43892 | .43225 |
| r0, temperature 1 | .24411 | .61634 | .43814 | .43286 |
| r0, temperature 0.9 | .24351 | .61577 | .43814 | .43248 |

Temperature 0.9 reuses the saved classification logits. The default r0
result differs by +0.00061 with a paired interval of [−0.00225, 0.00345].
Both pipelines beat the constant on all 48 datasets. Small aggregate
differences can hide larger per-dataset changes. This makes a broken
forward path unlikely to explain the large [from-scratch gap](from-scratch.md).
The [reader](check_released_path.py) writes private predictions and
diagnostics locally. It never writes a new checkpoint. The training code
always starts from random weights or its own prior training state.

## What about optimizer updates?

The [optimizer check](check_optimizer.py) uses fresh networks. For each
step, give the two optimizers the same starting parameters and gradients,
keeping their separate momentum histories. Compare the changes to the
weights over three steps on each of two sizes and both tasks. Across
these 12 CPU comparisons, the minimum cosine with the isolated package
is 0.91489 for [the earlier implementation](optimizer-drift.json) and
above 0.99999999 for [the FP32 update](optimizer-fp32.json). The latter
has maximum relative error below 0.000095. Runs from 2,500 steps onward
use this update with BF16 autocast on the forward path. These CPU checks
cannot establish GPU numerical identity or a causal training benefit.

## Reproduce locally

Set `DOC=docs/verification/issue367/tabicl`, `PYTHONPATH=src:scripts:scripts/mixture367` and
`OMP_NUM_THREADS=1`. Set `VCPU` to the isolated Python executable, `UP` to
the directory containing both official checkpoints and `TABLES` to the
populated local development directory. `OUT` is the private output root,
`BASE` the directory with the [diagnostic tree controls](check_reference.py).
The script checks both checkpoint digests. The wheel SHA-256 used here
was `e90d979c5e4e93848d48ebe42fcdf77181617a57c56c1ac18b92bd81aa734f0f`.
Package versions and inference options are in the score file.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
"$VCPU" "$DOC/official_reference.py" --tables "$TABLES" --checkpoints "$UP" \
    --out "$OUT/official/single"
"$VCPU" "$DOC/official_reference.py" --tables "$TABLES" --checkpoints "$UP" \
    --out "$OUT/official/single" --verify
"$VCPU" "$DOC/check_backbone.py" --out "$OUT/backbone-conformance.json"
"$VCPU" "$DOC/check_backbone.py" --perturb --out "$OUT/backbone-perturbed.json"
"$VCPU" "$DOC/check_objective.py" --out "$OUT/loss-conformance.json"
"$VCPU" "$DOC/check_optimizer.py" --optimizer muon-v2 --out "$OUT/optimizer-drift.json"
"$VCPU" "$DOC/check_optimizer.py" --optimizer muon-v2-fp32 --out "$OUT/optimizer-fp32.json"
for option in "" "--verify"
do
  "$VCPU" "$DOC/check_released_path.py" --tables "$TABLES" --checkpoints "$UP" \
    --reference "$BASE/reference.json" --out "$UP/through-r0" $option
done
python "$DOC/compare_reference.py" --root "$OUT" --reference "$BASE/reference.json" \
    --names equivariant-pairs-a equivariant-pairs-b --out "$OUT/released-reference.json"
```

Omit `--names` to compare only the released model and the tree. Each
additional name requires the corresponding `-dev.json` and `-private.json`
produced by `mixture367.tabicl_transfer`. The official evaluation resumes
a partial pass only if the stored metadata and per-dataset digests match.
After completion, use `--verify` for a score replay without model inference.
