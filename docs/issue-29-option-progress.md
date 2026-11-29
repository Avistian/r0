# Issue 29 generator audit in progress

The full issue remains open. This initial map identifies reusable components and
known gaps; it is not family-level acceptance. Generator delivery now includes
#28, #29 and #30; presentation is deferred to #126.

| Requirement | Inspected implementation and remaining work |
| --- | --- |
| T29-01 Direct trees | `RecursiveForestPlan` and [standalone DirectForestRecipe tasks](issue-28-direct-forest-tasks.md) have API/CLI generation, archive replay, row ownership and [campaign allocation](issue-30-direct-forest-campaign.md). Remaining acceptance includes the full split-law/budget/extreme-case crosswalk and standalone numeric/diversity evidence. |
| T29-02 Oblivious trees | `JointTreeFunctionRealization` retains selected features/threshold rows and Gaussian vector leaves. Still audit standalone construction, preference laws and matched-budget comparisons. |
| T29-03 Fitted trees | DT/ET/RF/GB and XGBoost fit/export primitives exist, including parameter samplers and independent/population lifecycles. [RF/ExtraTrees resampling](issue-29-forest-resampling.md) now exposes explicit bootstrap, row-sample and feature-subset controls. A versioned per-task prior now samples these controls with fixed/categorical, count and fractional laws. Still audit standalone profiles, conditional regimes and source-specific fit distributions. |
| T29-04 Outputs | Scalar/vector and native-classifier primitives exist. [Standalone probability forests](issue-29-probability-forests.md) now expose Dirichlet/logistic-normal/fixed/one-hot leaves, 2–100 declared classes, sampled/argmax labels, and retained absent classes. Cross-family probability composition, frozen score adapters and noise portfolios still need requirement-by-requirement audit. |
| T29-05 Ensembles | Recursive mean/vote, standalone weighted arithmetic/geometric probability pooling and weighted hard voting, fitted probability/boosting evaluators, weighted score ensembles and [sampled common-stream coupling](issue-29-coupled-ensembles.md) exist. Versioned shared Gaussian factors now provide continuous nonnegative latent-logit correlation for distinct probability leaves, with task/population/tree/leaf-rank groups. [Structure-only stream coupling](issue-29-coupled-ensembles.md) now separates routing from independent leaf models for hard/soft/categorical/mixed and pruned trees. RF/ExtraTrees already share a synthetic fit table internally; [explicit resampling controls](issue-29-forest-resampling.md) add bootstrap, sample-count/fraction and feature-subset settings. Sharing populations across separate fitted nodes and broader standalone disagreement evidence remain open. |
| T29-06 Extensions | Authored soft trees now compile sparse oblique splits and constant/linear/activated vector leaves into existing frozen networks. See the soft-tree contract. Exact hard oblique routing with either equality rule now uses projection plus frozen recursive traversal. Exact authored categorical-subset predicates and a generated tree example now exist. Hard-routed model leaves now compile constant/linear/activated scalar or score-vector models with exact routing. A bounded balanced hard/soft sampler now retains request, snapshots and compiled recipe with JSON replay. Sampled hard/soft pruned shapes now add an explicit depth-preserving unbalanced law. Category-subset split sampling and a categorical model-leaf compiler now exist. Shared-input score ensembles now combine hard, categorical-model and soft trees by mean/weighted mean/signed sum. Balanced/pruned categorical task profiles now sample complete trees and retain per-task CLI receipts. Per-task mixed-family ensemble sampling now retains ordered member receipts and weights. Further mixed-split categorical portfolios, correlated/size/weight ensemble priors and broader combinations remain open. Per-task construction now embeds its receipt in dataset archives and checks request-bound resume identity. |
| T29-07 Populations/hyperpriors | Hard oblique and model-leaf helpers now retain existing joint, mixed/source, sampled-source and prototype roots; five population cases verify matched rows and archives. Broader hyperprior/dependency coverage and diversity audit remain open. |
| T29-08 Extremes/failures | [Hand-derived boundary and structure cards](../tests/fixtures/tree_extremes/README.md) cover inclusive threshold ties, neighbouring float64 values, nuisance features, a constant stump, one occupied leaf, a repeated split with an unreachable leaf, two- and three-way class-vote ties under each tie policy, ±max-float64 and subnormal leaves, an exactly cancelling ensemble, identical-tree forests, a depth-10 tree using one of three features, a leaf only the float64 value 5e-324 reaches, and an imbalanced task with an absent class. They check paths, outputs, generated-task leaf counts and saved-archive replay; `scripts/tree_extremes_walkthrough.py` retains the observed values. The cards record that the regression mean rounds each leaf/tree-count quotient first: the smallest subnormal leaf averages to 0 and a three-tree identical forest can differ from its member by one ulp. [Fitted-ensemble aggregation cards](../tests/fixtures/tree_extremes/README.md#fitted-ensemble-aggregation-cards) add a probability-average versus hard-vote counterexample, which the standalone probability pool reproduces, and binary and multiclass boosted predictions decomposed into initial score plus learning-rate-scaled stages. They include a margin-0 tie, the tree-to-class layout and ordered non-contiguous class labels. `scripts/fitted_ensemble_walkthrough.py` retains the observed values. Fitted-export parity and diversity/resource reporting remain open. |

[Soft-tree contract and current limits](issue-29-soft-trees.md).
The authoritative full requirements are [#29](https://github.com/Avistian/r0/issues/29).

The later [mixed-tree implementation](issue-29-mixed-trees.md) adds numeric and
category-subset predicates within one tree, including balanced/pruned per-task
sampling, both equality rules and archived CLI generation. It supersedes the
mixed-split implementation gap in T29-06 above; correlated and ensemble priors
and broader combinations remain open.
Do not infer that an unlisted paper option is complete or deferred.

[Hard oblique task contract and exact equality rules](issue-29-hard-oblique-trees.md).

[Exact category-subset predicates and generated tree example](issue-29-category-subsets.md).

[Hard model-leaf task contract](issue-29-model-leaves.md).

[Tree feature-population integration](issue-29-tree-populations.md).

[Sampled hard/soft extension portfolio and remaining limits](issue-29-tree-extension-sampling.md).

[Sampled ensemble size and weight priors](issue-29-ensemble-priors.md) now add
bounded categorical member counts, weighted template choices with/without
replacement, and equal/Dirichlet/lognormal/signed-normal score weights, with
per-task archived realizations. This closes the initial size/weight-prior primitive
gap in T29-06; common-stream coupling is also now implemented. Continuous leaf dependence,
cross-node shared fitting populations and source-specific portfolio verification remain open.

See the [current completion audit](generator-completion-audit.md); older component
limits are historical when a linked successor implements them.
