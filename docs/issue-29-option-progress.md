# Issue 29 implementation and acceptance ledger

The [current scoped closure checklist](issue-29-closure-checklist.md) distinguishes
verified operations, remaining local reporting work and external qualification.
The full issue remains open. This replaces historical gap statements with current
component availability and explicit evidence limits. Baseline core implementation
is `4a5083cb604c0276b1cf0eb6a2ada02cc152f577`; proposed deliveries are labeled below.
Generator scope stays in #28, #29 and #30; presentation alone belongs to #126.

| Requirement | Available component and remaining qualification |
| --- | --- |
| T29-01 Direct trees | `RecursiveForestPlan`, [DirectForestRecipe tasks](issue-28-direct-forest-tasks.md), archive replay and [campaign allocation](issue-30-direct-forest-campaign.md) exist. Hand-derived cards cover selected boundary/structure behavior. Complete split-law/budget equivalence and production diversity are not established. |
| T29-02 Oblivious trees | `JointTreeFunctionRealization` retains features, thresholds and Gaussian vector leaves. The I2 function audit verifies weighted feature selection, calibration thresholds, Gaussian leaves and mean reduction. Complete portfolio comparison remains separate. |
| T29-03 Fitted trees | DT/ET/RF/GBDT and XGBoost fit/export, [resampling controls and priors](issue-29-forest-resampling.md), independent/population lifecycles and [shared sibling populations](issue-29-shared-fit-populations.md) exist. The [90-cell finite matrix](issue-29-backend-compatibility.md) checks native outputs and replay for authored rows; it does not establish unknown source fit distributions. |
| T29-04 Outputs | Scalar/vector, native classifiers, [probability forests](issue-29-probability-forests.md), score adapters and pooling exist. The finite matrix checks backend classification labels/probabilities where applicable; complete source-specific output/noise portfolios remain qualified. |
| T29-05 Ensembles | Mean/vote/probability pooling, score weights, [stream and structure coupling](issue-29-coupled-ensembles.md), continuous shared Gaussian leaf factors, and [cross-node shared fitting](issue-29-shared-fit-populations.md) exist. Matrix packets retain paired outputs, equality/duplication and finite-probe correlation; distribution-wide diversity remains unmeasured. |
| T29-06 Extensions | [Hard oblique](issue-29-hard-oblique-trees.md), [soft](issue-29-soft-trees.md), [model leaves](issue-29-model-leaves.md), [categorical models](issue-29-categorical-model-trees.md), [mixed splits](issue-29-mixed-trees.md), balanced/pruned sampling, [score ensembles](issue-29-score-ensembles.md) and [size/weight priors](issue-29-ensemble-priors.md) exist. Their bounded compositions do not prove every source portfolio. |
| T29-07 Populations/hyperpriors | [Population integration](issue-29-tree-populations.md), versioned parameter priors and shared full/bootstrap fitting populations exist. Matrix cells retain fit rows, indices and parameters. Broader source-law dependencies and diversity qualification remain open. |
| T29-08 Extremes/failures | Baseline cards cover ties, adjacent thresholds, stumps, occupied/unreachable leaves and vote ties. Main also retains the [finite-score cards](../tests/fixtures/tree_extremes/README.md) for maximum/subnormal leaves, exact cancellation and identical forests, including the quotient-first mean rounding limits. Rare/deep/imbalanced paths and fitted aggregation cards are recorded in the promotion PRs below. Matrix packets retain native comparison failures and separate local phase timings. Production throughput, GPU and downstream benefit remain NOT_MEASURED. |

## Deliveries awaiting integration

The following earlier reviews merged into feature branches, so their content is
not assumed present on main. These thin promotions preserve the reviewed commits:

- [#143](https://github.com/Avistian/r0/pull/143): six ensemble/finite-score cards,
  rational-arithmetic oracle, 87 focused tests and all 11 then-current cards passed.
- [#145](https://github.com/Avistian/r0/pull/145), stacked on #143: rare branch, deep
  sparse and imbalanced cards; 30 focused tests and all 14 cards passed.
- [#148](https://github.com/Avistian/r0/pull/148), stacked on #145: probability
  averaging, sigmoid-boost and softmax-boost native aggregation cards; 69 focused
  tests and all three standalone cards passed.
- [#157](https://github.com/Avistian/r0/pull/157): finite 90-cell compatibility
  verifier; 90 passed, zero failed, two verifier tests and static checks passed.

These are recorded focused observations, not exhaustive-suite or final-head
acceptance. Retarget stacked promotions to main after their parent lands.

## Atomic source dispositions

The [63-record tree crosswalk](research/0028-tree-delivery-crosswalk.md) preserves
all inventory IDs and qualifications. I1.code.14 is explicitly the accepted safe
finite-input rejection adaptation; historical NaN repair remains unimplemented.
I1.boundary.01, F1.boundary.06 and M2.outer.06 retain pending exact-composition
acceptance. Existing finite neural/forest quotas and proposed named Mitra weights
do not establish source component equivalence. Issue #30 owns their full
cross-family integration and the other inventory records. Unknown laws remain
UNKNOWN, not invented defaults or silent exclusions.

The authoritative requirements remain [#29](https://github.com/Avistian/r0/issues/29)
and the [completion audit](generator-completion-audit.md). No component mapping,
fixture success or source-shaped recipe closes those complete requirements.
