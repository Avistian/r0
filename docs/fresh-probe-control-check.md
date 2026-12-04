# Fresh controls for generator difficulty screening

The fixed 900-task follow-up passes all nine analytic control/type checks.
The preceding 108-task run remains **INVALID** because its binary pure-noise
intervals were too wide. Neither result establishes downstream foundation-model
benefit or acceptance of any candidate generator.

The analytic controls use three independent standard-normal features, 256 rows,
192 context rows and 64 query rows. Easy targets are x0 for regression, sign(x0)
for binary classification and argmax(x0,x1,x2) for multiclass. Nonlinear targets
are x0 squared, binary XOR of the first two signs, and absolute-x0 bins at
0.43/0.97. Noise targets are independent normal or uniform class draws.
These are explicitly authored diagnostic fixtures, not claimed paper generators.
The fixtures retain all values and split identities; the probe sees only context.

Both runs use the public `probe_learning_curve`: nested sizes 8/32/128, 64 held-out
context rows, three repeats, 32 forest trees of depth six, ridge one, and probe
seed 2,800,099. Regression uses the public bounded loss, not R²; classification
uses misclassification loss, not AUROC. Repeats are collapsed within each task
before 2,000 whole-task bootstrap resamples, seed 2,800,099. Intervals are
exploratory percentile 95% intervals, not a simultaneous catalogue-wide guarantee.

## Retained first result and fixed follow-up

The first run used 12 tasks per control/type cell and seeds starting 2,810,000.
All easy/nonlinear checks and regression/multiclass noise checks passed. Binary
noise's linear improvement over constant had interval [-0.0035,0.0382], and
forest improvement [-0.0048,0.0447]. Both exceeded the predeclared upper tolerance
0.02, so the complete screen was INVALID, not evidence that noise was learnable.

Before the follow-up, the budget was fixed at 100 **new** tasks in every cell,
starting seed 2,910,000. Equations, learners, threshold and inference method were
unchanged. This was one declared sample-size increase, not a retry-until-pass loop.
All 900 requested tasks and all folds completed. Every easy-control linear gain
and nonlinear forest-over-linear gap had lower bound above 0.02. Every noise
linear/forest gain had upper bound at most 0.02. All nine cells passed.

An additional protocol defect became visible: easy tasks can show context gains
and differences between learners. The revised usefulness design therefore requires
candidate difficulty gains **in excess of matched independent easy controls**.
Absolute context improvement alone cannot certify difficulty. The first protocol
is not retroactively called a successful nontriviality check.

## Reproduce and inspect

```bash
python scripts/run_check.py python scripts/confirm_probe_controls.py \
  --out /tmp/probe-controls-initial
python scripts/run_check.py python scripts/confirm_probe_controls.py \
  --tasks-per-cell 100 --seed-base 2910000 --out /tmp/probe-controls-followup
```

Each command refuses an existing output directory and writes the full manifest
before its first fit, then all raw folds/predictions/losses and analytic tensors.
Compact committed receipts under `docs/examples/fresh-probe-controls/` retain both
outcomes, per-task statistics and SHA256 hashes for every raw report and fixture.
The original raw artifacts remain at the paths in each `protocol.json`; these
local paths are not hosted artifacts. Reproduction requires the pinned dependency
versions reported in the raw folds and source hashes in the protocol.

The follow-up performs 16,200 small linear/forest fits, **zero r0/TFM training
updates**, and no real-data or cloud execution. It validates the diagnostic controls;
candidate-generator evaluation is a separate report. See the [final usefulness
protocol](generator-usefulness-final-check.md) in delivery PR #186.
