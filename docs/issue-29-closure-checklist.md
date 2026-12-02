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

## Cross-ticket and integration boundaries

| Carryover | Remaining action and owner |
| --- | --- |
| All 63 source records | Preserve each source/version and qualification; use [scoped acceptance groups](research/0028-tree-scoped-acceptance.json) to distinguish verified operations from implemented but incompletely measured portfolios. Complete-source `final_acceptance` is distinct from these operation statuses. #29 owns this reconciliation. |
| F1.boundary.06 | DELIVERED finite composition in [#226](https://github.com/Avistian/r0/pull/226), `31936a2`:12 saved/online matches using a named P1-weight-law synthetic MLP companion and bounded TabForest with authored1:1 weights. Source-profile/weight equivalence remains UNKNOWN/NOT_VERIFIED; no TabPFN model predictions participate. |
| M2.outer.06 | Tree inputs are available. #154 supplies seven named classification roles and published weights; #30 owns composition evidence and caller-profile qualification. Undisclosed profile details are UNKNOWN, not absent tree algorithms. |
| I1.boundary.01 | Source selection/retry interfaces are implemented; [dynamic-source contract](research/issue-28-tabicl-dynamic-source.md) records the table/group addressing. Earlier authored70/30 finite quotas are distinct from source selection, not evidence that the latter API is absent. #30 retains the full profile qualification. |
| Tree diversity report | DELIVERED finite evidence: [#183](https://github.com/Avistian/r0/pull/183) `d87d977` retains48 direct cases/144 trees/181 eligible boundary crossings; [#185](https://github.com/Avistian/r0/pull/185) `d3968e2` adds90 fitted cells/660 trees/1741 crossings from the retained native packets. Depth, occupancy, entropy, split-use and phase scopes are explicit. Fitted occupancy uses fit rows, not unseen query rows. |
| Final integration | #143/#145/#148/#157 and later report changes need integration and checks at the resulting head. Parent's combined-runtime `a1c9d89` run passed 8,384 tests plus one expected skip, but excludes later script-only evidence; it is not every PR's exact-head acceptance. Merge remains a separate authorized-maintainer action. |

## Explicit non-blocking qualifications and external work

I1.code.10 is the named frozen independent-calibration adaptation, not upstream
refit-on-forward behavior. I1.code.14 is the accepted finite-input rejection
adaptation; source NaN-to-zero is not implemented. These are visible dispositions,
not missing implementations secretly counted as source-equivalent.

The later [LimiX row reconciliation](issue-29-limix-reconciliation.md) adds56 exact
L1/L2 IDs, including three already present in the tree63. It distinguishes existing
components, newly verified finite adaptations, source-unknown laws and issue39.

Undisclosed paper laws require source disclosure to establish exact reproduction;
additional CPU runs cannot recover them. Hosted Colab/Drive durability needs an
actual hosted run; 100M storage/throughput and downstream learner benefit need
separate operational/training work under #30 and #33/#36. They are NOT_MEASURED.
UI and interactive teaching remain #126. The finite local tree report is now delivered; integration remains an exact-head
maintainer responsibility.
