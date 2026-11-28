# Standalone direct-forest tasks

`DirectForestRecipe` combines `RecursiveForestPlan` with `MixedFeaturePlan`.
The shared `generate_task`, JSON recipe decoder, CLI, task archives and resume
path accept it. The generator samples features and forests directly: no fitting
table, fake targets, sklearn model or quantile buckets are involved.

The existing [recursive source contracts](issue-28-mitra-recursive-forests.md)
remain selectable. `mitra-prose-v1` uses random-start cyclic classification leaves;
`mitra-algorithm4-v1` uses zero-start cycling while retaining the unused random-start
draw. Both support regression. `r0-extension-v1` retains the core's extra split,
leaf and tie options. The wrapper exposes a single native target; vector-valued
forest components remain available through their existing graph APIs.

## Lifecycle and row identity

- `frozen-function`: one forest is shared by the dataset; `populations` must be one.
- `fresh-forest-per-row`: the record retains one forest per original row;
  `populations` must equal the requested row count. This source variant is an
  ordered stochastic population, not one shared function across the dataset.

Generation evaluates original input row `i` with original forest `i` before
selecting context/query indices. Changing only split or context size preserves
the source-task identity, inputs and labels. A new task ID samples new features
and forests. Forests use independent streams keyed by source seed/task identity;
this is an explicit r0 RNG policy, not claimed upstream bitwise reproduction.

`RealizedDirectForestRecipe` binds the request, mixed-feature population and full
forest construction record to that identity. Replay verifies raw draws and tree
construction deterministically, including row ownership; it does not choose a
new random forest or fit an estimator. A frozen record rejects a different
seed/task ID. Use its `.request` to generate fresh source tasks.

Classification emits the actual majority label as an int64 category code, with
an explicit tie rule. Regression emits the arithmetic mean of leaf values.
Features retain their categorical schema and full vocabularies. No classes are
injected to force a balanced task. Generic target-adapter paired operations are
rejected for these native outputs.

## Running and resuming

```sh
r0 generate --config configs/generation/direct-forest-cpu.json --out /path/to/direct-forest-run
```

Repeat the exact command and output path to resume. The example selects the
Algorithm 4 class law with the per-row lifecycle, three features, 16 rows, two
trees per row and maximum depth two. These bounded settings are explicit r0
choices. The request supports all core depth, termination, interval and tie
controls, plus numeric/mixed feature settings; it does not silently replace a
rejected configuration with a smaller forest.

Generation requires CPU. The task wrapper admits 16–20000 rows, subject to the
forest lifecycle's own population cap and conservative node/raw/storage limits.
The default node cap is 1024 across the complete forest population, so large
per-row requests need deliberately chosen profiles. The preflight sums the
forest and feature-population estimates before sampling. Caller and retained
limits intersect; these estimates are not measured process-memory guarantees.

The independent-source coverage gate accepts fresh `DirectForestRecipe` requests
and rejects frozen realizations. The [V4 campaign](issue-30-direct-forest-campaign.md)
adds 24 explicit direct-forest cells; earlier campaign versions are unchanged.
The pinned Colab notebook now includes this profile.

## Validation

Eight source/lifecycle/task combinations were compared with an independent
node-by-node traversal and exact replay. Checks cover split invariance, native
schema/labels, saved archives, resume without duplicate generation, source identity
and row tampering, lifecycle mismatch, caller limits and combined-budget admission.
Ignored evidence is under `docs/evidence/issue-28-direct-forest-task/`. The CLI
example saved four tasks and repeated with zero new generation. These local
checks do not establish 100M performance or complete #28 acceptance.
