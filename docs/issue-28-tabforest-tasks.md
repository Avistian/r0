# Standalone TabForest batch tasks

`TabForestRecipe` connects the source-shaped task sampler, independent Gaussian
fitted tree, categorical feature conversion and batch-dependent target buckets.
It works through `generate_task`, JSON requests, the generation CLI and saved-run
resume. Frozen `RealizedTabForestRecipe` records replay without fitting either a
tree or a quantile transformer.

```python
from r0.modules import priors as p

task = p.generate_task(p.TabForestRecipe(), seed=28, task_id=19)
```

The default is a 10,000-row batch, 5,000 context rows, feature bounds 3–100,
class upper bound 10, depth bounds 1–25, independent fitting base 1,000, and
categorical features enabled. Feature/depth upper bounds are exclusive unless
the two endpoints are equal; equal endpoints select that fixed value without a
draw. Classes are sampled from `[2, max_classes)`. The context split is an r0
addition, not a transformation fitting boundary.

For a smaller saved run:

```sh
r0 generate --config configs/generation/tabforest-batch-cpu.json --out /path/to/tabforest-run
```

Run the identical command to resume. The committed example requests four tasks
of 256 rows each, with source base 1,000 and varying feature counts. The same
request format can be used in a coverage stratum. The explicit `generator-campaign-candidate-v2` profile includes eight TabForest
cells alongside all 132 original cells. The pinned Colab notebook still selects
the earlier candidate; its existing runs retain their identity.

## Source sequence and explicit adaptations

The reference is the [pinned generator](https://github.com/FelixdenBreejen/TabForestPFN/blob/53114795d3c96f87348a7ccbb675665e9d3e5243/tabularbench/data/synthetic_generator_forest.py).
The implemented sequence is:

1. Draw classes, categorical fraction if enabled, depth, feature count, then
   shifted-geometric cardinalities. Disabled categorical features consume no
   fraction draw. The categorical count is `floor(fraction * (features + 1))`;
   cardinalities follow `Geometric(0.5) + 1`.
2. Fit a best-split DT regressor with square-root feature subsampling on
   independent Gaussian inputs and targets. The retained `estimators` field is
   unused by DT, so it does not create an ensemble.
3. Draw a fresh Gaussian batch. Select categorical columns without replacement,
   fit uniform quantiles on each selected whole-batch column, and apply sorted
   random inclusive-upper buckets. Transform these inputs **before** prediction.
4. Predict the frozen tree, then independently fit whole-batch uniform target
   quantiles and random class buckets. Keep absent class slots; do not retry or
   enforce balance. Conditional class probabilities are unavailable and remain
   `None`, rather than being invented from the observed labels.

The numerical algorithm and distributions follow these source choices, but the
RNG policy is explicitly `r0-role-keyed-v1`. Shape, fitting inputs, fitting targets,
backend seed, fresh inputs, column selection, per-column cuts, target cuts and
split use distinct deterministic streams. This is not bit-for-bit reproduction
of the source's process-global random state. The source paper's base 1,024 and
fixed depth 25 can be requested explicitly; they are not silently substituted
for the signature defaults. The separate source script's 10,000-row **fitting
base** is also admitted explicitly via `base_size=10000`; it does not change
the generated batch size or the default base 1000. See the
[larger fitting-base checks](issue-28-tabforest-script-base.md).

## Lifecycle and replay boundaries

Both feature and target quantiles fit the whole generated batch, including rows
later assigned to query. This historical source behavior is explicitly labelled
`whole-batch-fit-v1`. It is not context-only preprocessing and must not be presented
as such. Changing the batch row count generates a new population and new maps.
Changing only `context_rows` or `split` preserves the source task and changes the
episode identity.

The realized record retains the request, sampled shape, fitted tree and fitting
provenance, selected categorical columns, frozen feature/target maps and task
identity. Reopening checks the source-bound shape and fitting streams, selected
columns, batch digests, quantile knots and cut streams. Knots are checked against
percentiles of deterministic batch values; no sklearn fitting method is called.
Generation evaluates the retained tree and maps. A realized record cannot be
used under a different seed/task ID: use its request to construct a new task.

Inputs carry explicit continuous/categorical schemas, and native integer targets
carry all declared class labels. Saved-run request matching handles sampled
feature counts without pretending that the request has one fixed task geometry.
The generic adapter noise/separation/sparsity pair helper does not apply to this
native target pipeline; edits should use the explicit request controls or
observation stages.

Current bounds: CPU, 16–20,000 emitted rows, at most 256 input columns, at most
100 output classes, fitting base 32–1,024, depth through 25, and at most 1,024
categories per feature. An over-limit geometric draw is rejected without clipping
or retry. Admission charges worst-case retained fitting data, tree nodes, batch
maps and evaluation workspace before fitting. This is an estimate, not a hard
OS memory cap or measured process RSS. Caller limits are also applied when a run
or saved recipe is opened.

## Verification and remaining scope

Focused checks cover an independent sklearn/tree-plus-literal-bucket oracle,
feature conversion before prediction, source shape draw order and exclusive
bounds, constant-bound draw bypass, typed categories, unavailable probabilities,
JSON/archive replay with backend fitting disabled, identity/map tampering,
context/split source identity, variable-shape run resume and admission before
fitting. Existing fitted-tree, pair, recipe-sampling and batch-network checks pass.
The shared recipe type union was moved to `recipe_types.py` to keep the dispatcher
under the repository's file-size limit; the fitted-realization decoder was
extracted without changing the existing fitted-node JSON contract.

Saved independent evidence includes a default 10,000-row task with 27 features,
22 categorical columns, five classes, depth 20 and base 1,000. Predictions and
labels have zero differences against a separately fitted sklearn oracle. Its
archive reopens successfully. A separate CLI run generates four tasks and resumes
with zero new tasks. Evidence is gitignored under
`docs/evidence/issue-28-tabforest-task/`.

This covers the combined standalone path for F1.code.01–04 and
F1.boundary.01–05 within the stated envelope. It is not a complete TabForestPFN
training/checkpoint reproduction. Source-mixture integration, the larger script
fitting base, broad campaign qualification and final current-head full checks
remain open, along with the other outstanding generator work in #28–30.
