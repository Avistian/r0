# Cyclic feature-index rotation

`FeatureRotationObservationStage(FeatureRotationPlan(shift=2))` joins the existing
ordered observation interface. For four columns, it produces `[x3,x4,x1,x2]`,
matching the column-index example in
[TabPFN Appendix C.2.6](https://arxiv.org/html/2207.01848v6#A3.SS2.SSS6)
(`P1.boundary.06`). This moves columns; it does not mix their numerical values.

A fixed nonnegative shift is reduced modulo current feature width. `shift=None`
draws uniformly from zero through width minus one using the existing task-addressed
observation-stage RNG. Uniform choice and right-shift direction are explicit r0
conventions; the paper does not specify their exact sampling implementation.
The realized shift and output-to-input column map are retained and replay-checked.

Values, feature kinds, category vocabularies, missing masks and mask probabilities
move together. Rotation is permitted after an unimputed mask because it never
fits from hidden values. All later column-addressed stages use the current order.
Existing immediate-imputation rules remain in force. Labels, posterior values,
row splits and target provenance are unchanged. No feature or target values select
the shift, and no query-dependent fitting occurs. This stage does not implement a
model-side test-time ensemble or claim a predictive improvement.

Reproduce the six-task saved/online walkthrough:

```bash
python scripts/run_check.py python scripts/feature_rotation_walkthrough.py \
  --out /tmp/r0-feature-rotation-example
```

The walkthrough compares every emitted column to literal source indices, checks
unchanged labels and strict replay, and checks archive resume makes no new tasks.
It covers regression, binary and multiclass tasks; zero learner updates occur.
Receipt: `docs/examples/feature-rotation/report.json`. Public tests additionally
check a mixed categorical schema with a fully missing column and tamper refusal.
