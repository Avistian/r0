# I2 graph, node and numerical-converter audit

This maps six graph, thirteen node and five numerical-converter inventory records
to current implementations. These are operator and composition checks, not full
TabICLv2 prior reproduction. Frozen calibration and mechanism lifecycles remain
explicit adaptations; latest-head full-suite acceptance is pending.

## Graph geometry

| Inventory ID | Implementation | Qualification |
| --- | --- | --- |
| I2.graph.01 | `CauchyGraphPrior`, `sample_cauchy_graph` | Only earlier-index parents are admitted, preserving forward DAG order. |
| I2.graph.02 | Retained global standard-Cauchy offset plus caller offset | Caller offset is explicit; no undisclosed hyperprior is invented. |
| I2.graph.03 | Retained source and receiver Cauchy propensities | Combined with global offset through a stable logistic probability. |
| I2.graph.04 | `JointWidthPrior`, `sample_joint_widths` | Named logarithmic latent widths plus reserved converter channels. |
| I2.graph.05 | Joint observation plans and geometry layouts | Observed/target references select channels; other channels remain latent. |
| I2.graph.06 | Full-width descendant functions with partial readouts | Hidden channels can affect targets despite exclusion from observed columns. This enables uncertainty; it does not guarantee nonzero uncertainty in every draw. |

The Cauchy sampler retains the entire proposal matrix, including unused diagonal
and backward entries, with the RNG chain. Its scalar oracle independently draws
global/source/receiver values and proposals, computes edge probabilities, and
checks the final generator tail. Empty and dense extremes remain valid; budgets
reject without graph-conditioned retries. Complete geometry tests exercise all
three task types, observation subsampling, saved decoding and episode resplits.

## Node operators

| Inventory ID | Implementation | Qualification |
| --- | --- | --- |
| I2.node.01 | Ordered converter channel reservations | Numeric channels and categorical spans are reserved before latent-width planning. |
| I2.node.02 | Pipeline standardization and RMS-scaled channel weights | Retained positive weight realization; stable normalization avoids squaring large weights directly. |
| I2.node.03 | `calibrate_l2_normalization` | Frozen inverse RMS row norm with epsilon `1e-8`; not separate unit normalization of each query row. |
| I2.node.04 | Retained `node_importance` | Positive scalar applied after innovation, with the named logarithmic request. |
| I2.node.05 | Optional Gaussian structural innovation | Added after captures/converter state and before node importance; independent of root input generation. |
| I2.node.06 | `ParentCompositionPrior(mode="concat")` | One joint function consumes ordered concatenated parent channels. |
| I2.node.07 | `ParentCompositionPrior(mode="aggregate")` | Separate functions receive their declared parent slices. |
| I2.node.08 | Sum aggregation | Elementwise sum of parent-function outputs. |
| I2.node.09 | Product aggregation | Elementwise product; dependent-input moment checks remain required. |
| I2.node.10 | Maximum aggregation | Elementwise maximum across parent-function outputs. |
| I2.node.11 | Logsumexp aggregation | Stable logsumexp reduction with an independent NumPy oracle. |
| I2.node.12 | Concat-only mode | Explicit prior control; incompatible unused aggregation overrides reject. |
| I2.node.13 | Aggregate-only mode | Explicit prior control; all four source reductions are selectable. |

`parent_composition_plans.py` separates the TabICLv2 catalog from MITRA2 joint-plus-
linear-parent members and the broader r0 reduction catalog. The extra methods are
not attributed to TabICLv2. Parent tests check distinct channel slices, literal
reductions, all eight child function families, independent ancestor populations,
complete sampled replay and decoder/resource failures.

`test_causal_pipeline.py` includes worked intermediate values for function,
importance, L2, converter and final node importance. Sampled pipeline tests compare
captures before and after adding structural noise: captures remain the same while
descendant states change. Ancestral calibration uses finalized parent states, with
separate mechanism-fit and pipeline-fit receipts.

## Numerical converter variants

| Inventory ID | Implementation | State / captured value |
| --- | --- | --- |
| I2.converter.01 | Identity converter | Original value / original value. |
| I2.converter.02 | Kumaraswamy `historical-tuple` | Warped value / copied original value. |
| I2.converter.03 | Standard activation `historical-tuple` | Warped value / copied original value. |
| I2.converter.02.graph | Kumaraswamy `historical-graph` | Warped value / copied warped value, reproducing the graph alias outcome explicitly. |
| I2.converter.03.graph | Standard activation `historical-graph` | Warped value / copied warped value, with frozen activation calibration. |

The corrected `readout-only` variant is also available: descendants retain the
original value and the readout captures the warped value. No live tensor alias is
needed to preserve the historical graph behavior. `JointNumericalConverterPrior`
exposes the variant, selectable transformation branches and target-warp restriction.
A restricted target records forced identity without consuming a categorical draw
or changing the shared feature-converter catalog.

Kumaraswamy tests calculate a literal warped value independently and check both
observed features and child targets. Activation-converter tests compare state and
capture paths against the calibrated transform. This latter check establishes
routing, not an independent oracle for every activation primitive; see the
[activation audit](issue-28-i2-activation-audit.md) for those numerical checks.

## Source lifecycle boundary and outstanding qualification

The pinned [node implementation](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/graph_lib/_node_function.py)
requests channel weights, noise scale and node importance during transformation.
Our sampled pipeline records freeze these mechanism parameters during construction.
The independent-calibration API draws independent ancestor populations; its query
rows do not update fits. Separate actual-batch APIs now cover first-pass fitting.

Component availability alone is not evidence for source lifecycle equivalence.
First-pass incoming-batch integration, whole later-pass generation and the source
warm-up lifecycle are now available as described below. Their focused replay
checks do not establish full source-prior or latest-head full-suite acceptance.
These generator requirements remain distinct from the stable frozen API.
Shared named preference scopes also mean that a new pass must respect source
local/global/meta decisions rather than blindly resampling every scalar.

The related [sampling-law analysis](research/0028-node-pipeline-sampling-laws.md)
describes this distinction. Full source-mixture laws, empirical hidden-channel
uncertainty/diversity and 100M qualification remain outside this finite audit.

Focused evidence is gitignored under
`docs/evidence/issue-28-i2-structure-audit/`. Checked suites cover Cauchy topology,
width planning, sampled geometry, authored and sampled numerical pipelines,
channel spans, parent composition and numerical converter variants.

The [actual-batch pipeline fitter](issue-28-batch-pipeline-fit.md) now retains and
replays preprocessing fitted to supplied incoming rows. This is a prerequisite:
whole-graph ancestor binding is now covered by the numerical and typed pass APIs.

The [actual-batch graph pass](issue-28-batch-graph-pass.md) now fits numerical
functions and pipelines to the same executed row population, including post-noise
parent states. The [typed batch graph and dataset path](issue-28-typed-batch-graph.md)
adds all seven categorical modes, native labels, archive replay, parallel generation
and interruption/resume. Both first-pass paths now have dataset integration.

The [pipeline redraw component](issue-28-pipeline-redraw.md) preserves fitted
transforms and named local/meta/global scope while redrawing transform-time weights,
noise scale and importance. [Whole later-pass execution](issue-28-batch-continuation.md) now covers root
resampling, retained descendant fits and explicit pass histories. The source
[`ensure_iid` warm-up option](issue-28-warmup-datasets.md) now has dataset generation,
archive replay, parallel execution and resume integration. None of these additions establishes
complete source-mixture laws or 100M qualification.
