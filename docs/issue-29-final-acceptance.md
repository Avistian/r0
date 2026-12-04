# Issue 29 final scoped generator acceptance

The tree/fitting implementation and finite acceptance evidence are ready for
review, subject to the final combined-head checks. They are delivered in proposed
PRs, **not merged to main**. This document reconciles T29-01 through T29-08 and the
explicit carryover against frozen source `03c2c74` plus the named follow-ups below.
It does not equate paper disclosure gaps with absent algorithms, claim every
parameter combination, or close the issue administratively.

## Required portfolio

| Requirement | Delivered interface and finite proof | Qualification |
| --- | --- | --- |
| T29-01 Direct trees | `RecursiveForestPlan`, `DirectForestRecipe`, stored splits/leaves, both source variants and frozen/per-row lifetime. Existing 48-task/144-tree independent structural report; all14 extreme cards rerun and saved at03c2c74. | Named source variants remain distinct. Independent-threshold and ancestor-consistent laws retain their own source labels. |
| T29-02 Oblivious | `JointTreeFunctionRealization`, variance-weighted level features, calibration-row thresholds, Gaussian scalar/vector leaves and exact mean semantics. New18-cell source-plan/task/calibration matrix and saved replay in #278; prior I2 literal source audit retained. The existing #163 comparison uses direct/oblivious depth2/four-leaf budgets and common rows. | Independent calibration is an explicit adaptation; tree count/depth are sampled and retained. This matrix is not a matched-budget superiority comparison. |
| T29-03 Fitted | DT/ET/RF/GBDT/actual XGBoost, retained native model controls/version, frozen fits, shared population and full/shared/independent bootstrap. Existing90-cell backend/task/schema/resampling matrix (#157), native outputs/probabilities, threshold probes, chunk/permutation and no-refit archive replay. | The matrix's task axis is backend output semantics; its saved functional regression wrapper is not a classification training benchmark. One sibling group is the declared contract. |
| T29-04 Outputs | Scalar/vector score leaves, direct native labels, probability leaves and sampling, frozen score discretization and declared target adapters. Independent probability-mean/vote counterexample and sigmoid/softmax stage cards; new portfolio covers three task adapters and retains class counts/absent classes. | Direct labels, stochastic probability draws and discretized continuous scores are different laws, not interchangeable APIs. |
| T29-05 Ensembles | Independent/common-stream/structure-only coupling, size/template/weight laws, probability pooling, votes/ties and additive boosting. Direct/fitted reports retain paired outputs and signatures;14 extreme cards include duplicates/cancellation/correlation endpoints. | Coupling probability is a stream-selection probability, not a prescribed output correlation. Five-row correlations are finite probes. |
| T29-06 Extensions | Hard/soft oblique, categorical-subset and mixed splits; constant/linear/tanh/sine model leaves; balanced/pruned shapes; frozen gated network composition and sums/products. #278 cross covers384 declared cells; literal tree-times-linear saved/online witness below supplies a tree-child product. | The finite grid covers its declared axes, not every architecture or mixed-composition Cartesian product. These are r0 extensions. |
| T29-07 Populations/hyperpriors | Existing independent/correlated/clustered/bounded/heavy-tail populations, category cardinalities, redundant/nuisance controls and fixed/categorical/uniform/log/truncated per-task laws. Source option bundles point to complete public requests/configurations. Shared resampling is measured in90backend cells; extension/calibration schemas are measured in402additional cells. | Every declared marginal law being executable is not proof of every joint parameter bin. Unmeasured combinations and source-unknown couplings remain qualified. |
| T29-08 Extremes/failures | Fourteen literal direct cards, three fitted aggregation cards, native parity/boundary matrix and explicit empty-leaf counts. All17 existing cards regenerated/saved/reloaded at03c2c74; original independent answers are unchanged. New402cells retain every declared ID and verifier failures separately. | Valid weak, empty, imbalanced, duplicate, cancelling and saturated cases remain visible; numerical or admission failures are not silently retried. |

## Carryover disposition

The [63-record index](research/issue-29-final-acceptance/index.json) preserves every
original tree/fitting ID exactly once, with its source anchor, option name,
component status, concrete evidence and original qualification. Records are split
by [fitted](research/issue-29-final-acceptance/fitted.json),
[recursive](research/issue-29-final-acceptance/recursive.json),
[oblivious](research/issue-29-final-acceptance/oblivious.json),
[TabForest](research/issue-29-final-acceptance/tabforest.json),
[XGBoost](research/issue-29-final-acceptance/xgboost.json),
[direct-edge](research/issue-29-final-acceptance/direct-edge.json),
[product](research/issue-29-final-acceptance/product.json), and
[source boundaries](research/issue-29-final-acceptance/source-boundary.json).
Historical crosswalk PENDING values remain explicitly historical; they are not
silently turned into complete-paper VERIFIED values. These63 are inventory rows,
not63 algorithms or a coverage percentage of the723-record source inventory.

F1.boundary.06 has the delivered12-task named forest/MLP companion fixture (#226),
saved/online equality and independently reconstructed selector tickets. Its1:1
weights are **authored**, and the companion is not claimed to reconstruct the full
TabPFN synthetic prior. M2.outer.06 has available tree components and the90-cell
compatibility evidence; #154 supplies seven named classification roles and their
published weights. #30 owns outer routing/profile qualification. Undisclosed
component laws remain UNKNOWN; more CPU samples cannot establish them.

The compatibility matrix explicitly covers5backends ×3backend outputs ×2numeric
or coded-category schemas ×3outer resampling modes. Native categorical splits,
missing/nonfinite fit inputs, arbitrary multioutput classification, all backend
versions, GPU fits and production-scale tables remain excluded or NOT_MEASURED,
as the #157 contract states. Those exclusions do not hide an unimplemented
advertised cell. TabForest and Mitra source distinctions have separate named
presets and audits; they are not relabeled by this authored matrix.

[The standalone direct-forest inspection follow-up, #281](https://github.com/Avistian/r0/pull/281), repairs a real missing public
path found during final cross-family verification: saved direct tasks previously
fell through generic mechanism inspection. Its full-population custody and
row-owned trace are checked through saved public tasks; the separate ordered
wrapper integrates that validator under #30. This runtime repair, unlike the
new evidence-only report, requires the final combined check before completion.

## Retained numerical records beyond tests

The refreshed [direct extreme summary](research/issue-29-final-acceptance/direct-extremes-summary.json)
and [fitted aggregation summary](research/issue-29-final-acceptance/fitted-aggregation-summary.json)
account for14+3 requested cases with all answer/path/archive/replay checks true.
Individual files retain actual original rows and targets beside literal expected
answers, routes, occupancy and class counts. [Direct hashes](research/issue-29-final-acceptance/direct-extremes-hashes.json)
and [fitted hashes](research/issue-29-final-acceptance/fitted-aggregation-hashes.json)
bind the complete local archives and raw report packets. The existing native-backend
packet was reused after [checking all542 retained file hashes](research/issue-29-final-acceptance/backend-packet-integrity.json),
with zero mismatches; this was not a new native refit or backend run. The hand derivations
remain in `tests/fixtures/tree_extremes/README.md`; they are not generator output
copied back into expected answers.

The [tree-product manifest](research/issue-29-final-acceptance/tree-product-manifest.json)
and [report](research/issue-29-final-acceptance/tree-product-report.json) bind two
saved/online episodes of one authored function. A stump gives-2 at `x0 <= .25`
and3 otherwise, multiplied by `x1`; probes(.24,2),(.25,-1),(.26,2) give-4,2,6.
Every generated row is independently checked with this equation, archives and
online records agree, and resume attempts zero new tasks. This verifies the
cheap-product component. A separate [actual Kumo product record](research/issue-29-final-acceptance/kumo-tree-product-report.json)
passes the same literal equations and two saved/online episodes, verifying the
K1.structure.11 tree-child binding without claiming a sampled full Kumo prior.
The two constructor variants are deliberately matched controls, not four
independently sampled mechanisms.

The prior48direct and90fitted structural reports retain depth, split-use,
leaf/path entropy, empty-leaf and boundary-probe denominators. #278 adds the
extension/oblivious joint cells, signatures and disagreement/correlation with
separate construction, fitting, generation, evaluation, save/load/replay costs.
Failures, valid duplicates and source refusals stay in their respective records.
Timing is local bounded CPU evidence, not uncontended production throughput.

## Remaining gates and explicit non-blockers

No additional tree primitive is known missing within the reconciled scope after
the direct-inspection repair. Required next gates are review/integration of the
small follow-ups and exact combined-head validation; no claim is made that an
unmerged draft is already on main. Root records the exact-head required checks and any remaining validation
qualifications. Historical test counts are not substituted for them.

Source priors with undisclosed laws keep UNKNOWN/NOT_ESTABLISHED dispositions.
UI and interactive teaching are #126; downstream foundation-model benefit is
#33/#36 and NOT_MEASURED. Hosted/GPU/100M operations require separate evidence and
are not established by this tree packet. Optional unsupported generic or quality-selected posterior capabilities are
tracked separately and do not block these generator tickets.
