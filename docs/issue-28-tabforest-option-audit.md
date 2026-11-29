# TabForestPFN fitted-tree option audit

This reconciles the nine `REQUIRED_28` F1 records in the finite inventory. It is
an implementation mapping, not a claim of complete paper/checkpoint reproduction.
The source distinctions remain those recorded in the inventory: paper base 1024
and depths 1–25 versus code base 1000 and exclusive integer bounds.

| Inventory ID | Current implementation and remaining gap |
| --- | --- |
| F1.tree.01 | `FittedTreePlan(family="dt", task="regression")` and `fit_fitted_tree` fit Gaussian targets on Gaussian inputs, retaining both populations and all draw/backend metadata. |
| F1.tree.02 | `evaluate_fitted_tree` evaluates the frozen fitted mechanism on fresh inputs; the deep-tree check compares fresh-input predictions with an independently reconstructed sklearn estimator. No refit occurs during replay. |
| F1.tree.03 | Explicit fitting-row control and `FittedTreeParameterPrior` support base sizes within 32–1024 for the generic profile; the named TabForest square-root profile additionally admits up to 10,000 fitting rows. Smaller actual support populations use `PopulationTreePlan`; they are a separate lifecycle. |
| F1.tree.04 | Explicit depth control now supports 1–25 across fitting, saved tables, decoding and inference. |
| F1.tree.05 | Base 1024/depth 25 now fits, reopens and matches backend predictions; base 32 is admitted using its tighter row-count bound. This establishes the numeric envelope, not the entire paper task sampler. |
| F1.code.01 | `FittedTreePlan(version="tabforest-sqrt-fitted-tree-plan-v1", splitter="best")` explicitly selects a DT regressor with `max_features="sqrt"`. Legacy plan versions retain their backend defaults. Backend comparison and saved graph replay cover this component. |
| F1.code.02 | `FittedParameterLaw(kind="integer-uniform-exclusive")` now retains `[low, high)` semantics, correct admission extrema and raw replay for fitted integer parameters. The combined source task sampler is now available as `TabForestRecipe`; see the standalone task guide. |
| F1.code.03 | Base 1000 is an admitted explicit row value; it is not silently substituted for the distinct paper base 1024. The named `TabForestRecipe` defaults to base 1000. |
| F1.code.04 | The DT plan fits one tree per output regardless of its retained estimator-count field. This is distinct from an ensemble; the standalone task record explicitly identifies this unused control. |

## Deep-tree admission and replay

Each fitted binary tree is bounded by both its declared depth and the number of
fitting rows: `min(2**(depth+1)-1, 2*rows-1)` nodes. Every leaf must contain a
fitting row, and each internal split has two children. Bootstrap repetition does
not increase the fitting-row count. This avoids charging a full depth-25 tree
when only 1024 rows are available. Independent, sampled-parameter, actual-population
and sampled-population graph admission use the same bound. Existing total tree,
node, parameter and workspace caps remain active.

Saved split tables now admit at most 19,999 nodes and depth 25 to retain the
source script's 10,000-row fitting base. Generic independent plans still admit
at most 1,024 fitting rows, and their own node bounds remain enforced. Backend-fit validation
also checks each table against its particular plan's row/depth bound, preventing
a larger table from using a smaller plan's resource allowance. Inference traverses
the actual validated maximum depth rather than stopping at eight. No serialized
field, RNG schedule, fitting law or backend setting changed.

The new depth tests failed on the old cap and pass after the change. Checks cover
a real 1024-row fit with more than 511 nodes, JSON reopening, exact sklearn
agreement on 128 fresh inputs, a hand-built depth-25 chain, depth-26 rejection and
rejection of a large table under a false 32-row plan. Existing fitted-contract,
parameter-prior, population-reference and lifecycle tests also pass. Evidence is
ignored under `docs/evidence/issue-28-deep-fitted-trees/`. This is focused evidence;
the running earlier full-check snapshot does not contain this change.

## Explicit square-root split profile

For the source-code base-size setting, construct the plan explicitly:

```python
from r0.modules import priors as p

plan = p.FittedTreePlan(
    version="tabforest-sqrt-fitted-tree-plan-v1",
    family="dt",
    task="regression",
    input_width=9,
    rows=1000,
    depth=25,
    splitter="best",
)
```

The profile rejects other model families, classification fitting and random
splitters rather than silently overriding those controls. It retains the existing
Gaussian fitting populations and one-tree-per-output behavior; `estimators` does
not turn DT into a forest. The complete backend settings, including square-root
feature selection, are retained and checked when reopening a fit. Existing
independent plan versions and their serialized fields remain unchanged.

A 1000-row, nine-feature depth-25 fit matches a separately reconstructed sklearn
DT on fresh inputs. A graph fit also generates, reopens its JSON recipe and
round-trips through the dataset archive. Mutating the retained feature-subset
setting is rejected. Evidence is ignored under
`docs/evidence/issue-28-tabforest-profile/`. Exclusive fitted-parameter bounds now
have their own recorded law and three-engine NumPy/replay checks under ignored
`docs/evidence/issue-28-exclusive-parameters/`. The combined source task sampler is described in
[Standalone TabForest batch tasks](issue-28-tabforest-tasks.md); these checks alone
do not establish full prior reproduction.

The [pinned source generator](https://github.com/FelixdenBreejen/TabForestPFN/blob/53114795d3c96f87348a7ccbb675665e9d3e5243/tabularbench/data/synthetic_generator_forest.py)
also converts selected fresh-input columns through batch-fitted uniform quantiles
and random buckets before tree prediction. Its target scores then receive a
separate batch-fitted quantile transform and random class buckets. Feature
cardinalities use a shifted geometric law; equal feature/depth bounds bypass the
corresponding integer draw. Integrating this historical batch-dependent behavior
requires an explicit lifecycle and provenance contract. The existing context-fit
feature quantile path is not claimed as an equivalent source implementation.

## Frozen whole-batch quantile buckets

`fit_batch_quantile_buckets(values, classes=..., rng=...)` now supplies the
source's uniform-quantile/inclusive-upper-bucket operation for one supplied
column. It fits sklearn's quantiles on the entire supplied batch, up to 20,000
rows and 1,000 quantile knots, without subsampling. The frozen
`BatchQuantileBuckets` retains knots, sorted random cuts, calibration digest,
row count, backend version and initial/final caller RNG snapshots. JSON reopening
checks cut-stream replay. Applying the map reconstructs only transformer state;
it never calls `fit` and does not consume random draws. Classes are explicitly
bounded to 2–1024; admission errors and backend failures preserve the caller RNG.

This is deliberately labelled `whole-batch-fit-v1`: if the supplied batch contains
query rows, they participate in the transform. It is not context-only preprocessing,
and it is not the existing empirical midpoint quantile map. Duplicate knots,
constant columns, endpoints and exact bucket boundaries follow sklearn and the
source's first-inclusive-upper-cut rule. The calibration digest identifies the
fitting input; the map alone does not prove custody of that input. The enclosing
saved-task path must bind it to the retained batch.

Focused checks compare with independent sklearn fits and a literal bucket oracle,
exercise fresh inputs, JSON replay with fitting disabled, three NumPy engines,
invalid-input rollback and backend-failure rollback. Raw check output is ignored
under `docs/evidence/issue-28-batch-quantile-buckets/`. This closes a transformation
component for F1.boundary.01–03; the combined standalone task generator, shape/cardinality sampler, categorical
column selection and archive binding are now implemented in
[Standalone TabForest batch tasks](issue-28-tabforest-tasks.md). Source mixture and
broader campaign qualification remain open. No complete source-profile reproduction is claimed.
