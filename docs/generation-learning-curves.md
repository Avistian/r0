# Context-only learning curves

`generation.probe_learning_curve(task, protocol)` works on the same `TrainingTask`
returned by an online stream or loaded from a saved group. It measures fixed
learners; it does not select tasks, change adaptive sampling, or certify generator
correctness. Existing `probe_context` reports and feedback identities are unchanged.

```python
import json
from pathlib import Path
from r0.modules import generation as g

protocol = g.LearningCurveProtocol(
    train_sizes=(8, 32, 128),
    validation_rows=64,
    repeats=3,
    seed=0,
)
for task in g.load_group(Path("data-000000.zip")):
    report = g.probe_learning_curve(task, protocol)
    print(json.dumps(report, allow_nan=False))

# Inside an existing OnlineDatasetStream loop, use the identical call:
# report = g.probe_learning_curve(item.task, protocol)
# A diagnostic run must acknowledge with used_for_training=False.
```

There must be at least `max(train_sizes) + validation_rows` context rows for a
complete curve. Requested sizes that do not fit remain explicitly unavailable;
the function does not silently replace them with smaller fits. The first
`max_rows` context identities are eligible; omitted rows are counted. The caller
must keep task identity and archive/request hashes alongside the report: source
metadata does not enter the diagnostic itself.

## What is measured

Each repeat independently permutes the eligible context positions. The holdout
is fixed across nested training sizes within that repeat. Fits use only the
selected training labels and features. Numerical columns use training-only
median imputation and scaling; categorical/binary columns use training-only
one-hot vocabularies and a missing indicator. Unknown categories map to all-zero
category indicators. Ordinal/count columns are numerical. No feature selection
or hyperparameter search takes place on the holdout.

The three probes are a constant, ridge linear predictor, and bounded random
forest. Classification linear scores are ridge fits to one-hot training labels;
the largest score supplies a label. Forest fits use one CPU worker, fixed seeds,
and declared tree/depth limits. These are r0 diagnostic choices, not replicas of
a paper's filtering procedure. Models may fail to learn a valid problem.

Every available fold retains exact fit/holdout row indices, original-unit
predictions, held-out targets, per-row losses, means, and regression training
transforms. Regression loss is `e² / (v + e²)`, where `v` is the variance of that
repeat's held-out targets with a numerical floor. The implementation uses scaled
arithmetic; the retained scoring scale specifies the floor. This is a bounded
error proxy, **not R² or MSE**. The scoring scale is fixed across sizes and never
passed to the learner. Classification retains error and balanced error over
holdout-present classes, plus missing-class and single-class-fit indicators.
It does not report AUROC or probabilities.

Per-size summaries retain every repeat loss and the available/requested repeat
counts. Different sizes can have different unavailable repeats. Compare matching
repeat IDs when inspecting learning gains; do not subtract unrelated success-only
means. Repeated holdouts can overlap, so these repeats are not independent
datasets or confidence intervals.

## How to interpret a curve

- Low errors from a tiny-context linear learner are evidence of an easy problem
  for that probe. Compare with the constant baseline and class coverage.
- A stronger nonlinear learner improving over the linear learner demonstrates
  learnable structure missed by that linear probe. The XOR fixture illustrates it.
- Improvement as context grows is additional evidence of learnability. No
  improvement does not prove a task is noise or intrinsically unlearnable.
- Failure of all probes leaves learnability unresolved. Keep that population in
  the report instead of rerolling it until something succeeds.

No universal threshold is supplied and no task is rejected. Any later selection
policy needs explicit thresholds, preserved original/proposed/accepted counts,
and checks that it does not remove rare useful families. Downstream model benefit
and actual training consumption remain `NOT_MEASURED`.

## Bounds and isolation

The protocol caps context rows at 512, raw features at 64, encoded features at
256, classes at 64, sizes at eight, repeats at five, trees at 64 and depth at 12.
Defaults are smaller. This bounds workload, not wall-clock latency; callers must
measure their online generation/diagnostic budget and may run diagnostics on a
declared pilot sample instead of every training task.

Only context feature/label values are read. Query identity metadata is inspected
to reject overlap, with a fixed one-million-index cap; query feature/label values,
scores, probabilities, mechanisms and source metadata are not consulted. The API
requires CPU tensors. Invalid contexts, unsupported limits and numerical fitting
failures retain unavailable reasons, never a zero-difficulty substitute. There
is no global RNG mutation or timing in deterministic reports. Replay is scoped
to the retained protocol and recorded NumPy/scikit-learn versions.

## Verification

`tests/generation/test_learning_curves.py` exercises the public interface with
known linear, XOR, random-label and absent-class problems, query/truth poisoning,
malformed split identities, finite extreme unused labels, partial curves and
real saved/online/resumed task equivalence. The new tests live in the fast
generation suite. Independent review found overlap and unrelated-target
normalization defects; failing cases were retained before repairs.

These are diagnostic correctness checks, not proof that every generator obeys
its source law. The guide's larger offline LightGBM/linear report, 50-task
gallery, 1,000-task distributions and generation-vs-training throughput evidence
remain separate deliverables.
