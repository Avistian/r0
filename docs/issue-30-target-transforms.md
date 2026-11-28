# Regression target measurement transforms

`TargetTransformPlan` declares an ordered sequence of deterministic scalar
`MeasurementStage` maps, with separate source and observed unit labels. Supported
maps are affine scaling/shift, signed power, signed log1p, tanh, sine, exponential,
clipping and rounding. These are explicit r0 observation choices; they do not
claim a paper's undisclosed sampling distribution.

`apply_target_transform(plan, values, task_type="regression")` is the pure numeric
entry point. Inputs are finite CPU-compatible float64 vectors of 1–20,000 values;
it returns new values and leaves its input untouched. No label statistics are
fitted, no query-dependent calibration occurs and no caller RNG advances. Plans
admit 1–32 deterministic stages on scalar column 0. Classifier codes, noise
stages, feature mixing and other columns reject. Use the separate target noise
plan for stochastic corruption.

## Task and CLI integration

Set `ObservationRequest.target_transform` alongside its existing feature maps,
encodings and missingness plan. Target processing is fixed and recorded:
**original target → deterministic transform → optional target noise**.
Noise magnitude and heteroscedasticity therefore use the transformed units.
Target-driven missingness continues to use the original target, so changing a
target transform does not silently change mask draws or their driver. Feature
quantile maps still fit context features only.

```sh
r0 generate --config configs/generation/transformed-target-polynomial-cpu.json --out /path/to/transformed-run
```

The example combines a signed-log1p/affine target map, Student target noise,
context-fitted feature quantiles, feature scaling, categorical encoding and
censoring. Repeat the command with the same configuration and directory to resume.
An observation change requires a separate output directory.

The new v6 observation receipt records the ordered transform plan, unit labels,
original-target binding and source target origin. The archive retains original
targets and any original class probabilities only in privileged truth. Predictor
arrays contain transformed context labels and no original targets or query labels.
Latent scores remain source truth; they are not claimed to be the conditional
mean of the transformed target. `restore_observation_source` restores original
values, origin and source identity. Target noise has its own receipt and stream;
its identity is distinct from this deterministic transformation.

Reopening validates the transform and noise against retained original targets.
Modified observed values, conflicting source origins and mismatched requests
reject. Unit labels are descriptive caller declarations, not dimensional-analysis
validation. Clipping, rounding, periodic maps and zero scaling may discard
information; other maps can lose floating-point precision too. Retaining original
values is required instead of attempting a possibly impossible inverse. Nonfinite
outputs reject without implicit clipping or retry. Caller workspace bounds remain
active, including combined feature/target admission in the task wrapper.

## Evidence and remaining scope

Focused tests compare all eight maps with literal formulas, test order and
row-locality, preserve original arrays, reject category/noise misuse, and round-trip
plans. Task checks cover original-driver masks, transform-before-noise arithmetic,
archive learner/truth separation, source restoration, request binding and resume.
Legacy target-noise paths keep their v5 format; absent transforms are omitted from
legacy run/campaign documents so their canonical identities remain unchanged.
Raw evidence is ignored under `docs/evidence/issue-30-target-transforms/`.

This closes the explicit regression-map component of O30-04. Sampled/fitted target
transform policies, class-frequency laws and permutations, full difficulty controls,
and the remaining O30/M30 inventory are still open. Hosted Colab and latest-head
full-suite acceptance are not established by these focused checks.
