# Issue 29 scoped closure checklist

This audit follows the current top carryover checklist in issue #29. Main baseline
is `4a5083c`; listed follow-ups are proposed PR deliveries, not merged acceptance.
The 63-record crosswalk remains an index of the inherited inventory, not 63 methods
or a paper-coverage percentage. Historical numerical checks below retain their
original source scope; reading their reports is not a new experiment.

## Completed component requirements

| Requirement | Scoped status and inspectable proof |
| --- | --- |
| Direct topology, split routing and output variants (T29-01/04) | IMPLEMENTED: `RecursiveForestPlan`, `DirectForestRecipe`, named prose/pseudocode variants; [recursive audit](issue-28-mitra-recursive-forests.md) and [task contract](issue-28-direct-forest-tasks.md). Fixed versus per-row forest lifetime is explicit. |
| Oblivious source operations (T29-02) | VERIFIED within the recorded [I2 numerical audit](issue-28-i2-function-audit.md): standard-deviation weighted features with floor, retained calibration-row thresholds, Gaussian vector leaves, strict traversal and ensemble mean. The older statement that these preference laws were unverified is stale. Independent-calibration lifetime remains an adaptation. |
| Five fitted backends, three output types, two schemas and three resampling modes (T29-03/04/07) | VERIFIED for the authored [90-cell matrix](issue-29-backend-compatibility.md), PR #157 at `e79809c`: 90 passed, zero failed, retained native predictions/probabilities, fit rows, indices, archive replay and phase costs. Coded categories are numeric thresholds. |
| TabForest source distinctions (T29-03) | IMPLEMENTED and numerically checked in the [option audit](issue-28-tabforest-option-audit.md): paper base 1024/depth 25, code base 1000, square-root feature search and exclusive integer bounds. One-tree semantics are retained; an unused estimator argument does not create an ensemble. |
| Ensemble semantics and selected extremes (T29-05/08) | VERIFIED finite independent cards in #143 (`a3e6451`), #145 (`45ee462`) and #148 (`7dfdaf9`): finite/subnormal values, cancellation/duplicates, rare/deep/imbalanced paths, probability averaging and sigmoid/softmax stage reconstruction. Recorded focused runs were 87, 30 and 69 tests respectively; standalone cards retain numerical paths outside the test runner. |
| Selectable beyond-paper trees (T29-06) | IMPLEMENTED: hard/soft, oblique, categorical and mixed splits; constant/linear/tanh/sine leaves; balanced/pruned shapes; sampled ensembles and coupling. [Sampling contract](issue-29-tree-extension-sampling.md), [categorical models](issue-29-categorical-model-trees.md), [ensemble priors](issue-29-ensemble-priors.md), [coupling](issue-29-coupled-ensembles.md). Earlier documents' forward-looking categorical/ensemble gaps are superseded by these later implementations. |
| Readiness evidence (additional user request) | VERIFIED finite evidence: #163 fixed context probes; #169 saved-task harness; #172/#174 varied 1,000-task corpus with all requested IDs accounted for; #181 controlled GP geometry. These do not replace tree arithmetic correctness. |

## Remaining concrete closure work

| Carryover | Remaining action and owner |
| --- | --- |
| All 63 source records | Preserve each source/version and qualification; use [scoped acceptance groups](research/0028-tree-scoped-acceptance.json) to distinguish verified operations from implemented but incompletely measured portfolios. Complete-source `final_acceptance` is distinct from these operation statuses. #29 owns this reconciliation. |
| F1.boundary.06 | Tree-side `TabForestRecipe` and native parity inputs are available. #30 owns a named synthetic companion plus declared selector/profile and saved composition fixture. Undisclosed exact source weights/profile remain UNKNOWN; do not generate targets with TabPFN predictions. |
| M2.outer.06 | Tree inputs are available. #154 supplies seven named classification roles and published weights; #30 owns composition evidence and caller-profile qualification. Undisclosed profile details are UNKNOWN, not absent tree algorithms. |
| I1.boundary.01 | Existing 70/30 finite quotas are an authored allocation, not proof of the original IID selector or component law. #30 owns its final selector disposition. |
| Tree diversity report | Existing matrix retains sibling correlation, equality/function duplication, phase costs and failure denominator. It does not aggregate requested/realized depth, leaf count, split-feature use, path/leaf entropy, empty leaves and boundary-crossing bins across a declared tree portfolio. This is a concrete local reporting gap under #29, not a need for a new paper algorithm or paid training. |
| Final integration | #143/#145/#148/#157 and later report changes need integration and checks at the resulting head. Parent's combined-runtime `a1c9d89` run passed 8,384 tests plus one expected skip, but excludes later script-only evidence; it is not every PR's exact-head acceptance. Merge remains a separate authorized-maintainer action. |

## Explicit non-blocking qualifications and external work

I1.code.10 is the named frozen independent-calibration adaptation, not upstream
refit-on-forward behavior. I1.code.14 is the accepted finite-input rejection
adaptation; source NaN-to-zero is not implemented. These are visible dispositions,
not missing implementations secretly counted as source-equivalent.

Undisclosed paper laws require source disclosure to establish exact reproduction;
additional CPU runs cannot recover them. Hosted Colab/Drive durability needs an
actual hosted run; 100M storage/throughput and downstream learner benefit need
separate operational/training work under #30 and #33/#36. They are NOT_MEASURED.
UI and interactive teaching remain #126. These boundaries do not waive the local
tree report and integration actions above.
