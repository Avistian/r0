# Generator completion audit: issues 28–30

Audit baseline: `dd1a930a695f4b1383a3b49ba4192f99b43b20cb`, 2026-11-29.
**Full completion is not established.** This is a requirement reconciliation and
implementation queue, not a percentage or a replacement specification.

Authority is the accepted #28 specification at
`66e91e243581c21dcde3975246d5f383678e9cec`, plus the current generator-scope overrides
in issues [28](https://github.com/Avistian/r0/issues/28),
[29](https://github.com/Avistian/r0/issues/29), and
[30](https://github.com/Avistian/r0/issues/30). UI/explorer/interactive teaching
belongs to #126. Generator algorithms, headless numerical examples, and save/replay
remain here. Temporal behavior remains #39; actual external training consumption
and downstream benefit retain #33/#36 dependencies. No full or paid run is implied.

## What the audit corrected

The previous progress tables still described sampled mixtures, curricula, cost
allocation, adaptation, observed near-duplicates, and calibrated population pairs
as entirely missing. Their public implementations now exist. The updated tables
link the narrower contracts and preserve remaining limitations. The GP-root row
also incorrectly assigned an automatic-policy gap to #126: backend policy work
cannot be transferred to a UI ticket. Sampled GP-root intervention policies now
exist; their presentation remains separate.

Source-option inventory counts are extraction counts: 583 source/extension/
disposition records plus 140 specification anchors, not 723 independent algorithms
or 723 implemented options. Existing per-source audits are evidence candidates,
not an exhaustive acceptance matrix for every composition and execution path.

## Accepted #28 scope: evidence still needed for closure

| Accepted decisions | Current implementation evidence | Closure status |
| --- | --- | --- |
| 1, 4: broad source families and graph laws | Versioned topology/hyperprior, source-profile and per-source audit documents; finite source-option inventory. | Reconcile every required atomic ID with current implementation, adaptation and retained evidence. Do not infer completion from family names or search hits. |
| 2, 8: delivery and workbench | Headless `generate`, recipe decoding, archives, replay, numerical traces and campaign notebook exist. | UI portions moved to #126. Verify public headless paths and updated notebook availability for each remaining generator family. |
| 3: weak/degenerate draws and failures | Diagnostics, typed failure records, retained failed proposals, explicit policy quotas and terminal seals. | Full per-family valid/flagged/failed evidence and the effect of optional filtering remain to reconcile. |
| 5, 6: functions, parent composition, networks | Functional/native/converted DAGs; joint/per-parent mechanisms; standalone dense/sparse/block/skip/irregular/gated networks; Xavier and internal/edge noise additions. | Existing component audits do not prove every meaningful combination or all standalone architecture hyperpriors. |
| 7, 10, 16: observation roles, vector channels and native categories | Typed/topology role selection, native and converted categories, channel-aware inspection, categorical descendants and typed intervention APIs. | Audit the complete role/channel/type composition matrix and saved examples. Integer-valued continuous outputs do not count as native categorical support. |
| 9, 14: interventions | Scalar/typed sampled policies, matched/population comparisons, GP-root policies and calibrated population pairs. | Preserve remaining recalibration/lifecycle qualifications; do not relist already delivered baseline-calibration pairs as missing. |
| 11, 13: preferences, roots, matrices, noise | Network/graph shared-preference priors, matrix/source-root audits, prototype/Gamma converter priors and edge-innovation contracts. | Reconcile the finite option ledger and meaningful compositions. Undisclosed source laws stay qualified; no whole-checkpoint reproduction claim. |
| 12: fixed calibration | Independent calibration, retained actual-batch reference modes, fresh query lineage and immutable baseline calibration across interventions. | Larger row-owned calibration populations and categorical-logit/probability calibration need separate supported-contract dispositions. Current numeric normalization does not scale category codes. |
| 15: workload and 100M design | Lazy global IDs, exact quotas, shards, restart/skip, replacement rounds, notebook/guide and bounded local pilots. | 100M planning is not 100M execution qualification. Supported-size/resource measurements, storage/throughput and actual hosted/GPU evidence remain separate. No maximum Cartesian product is promised. |
| 17: structural trees | Direct/oblivious/fitted trees, actual XGBoost, row-owned and frozen lifecycles, typed DAG placement and independent backend checks. | Complete source-option and meaningful composition reconciliation, retaining exact lifecycle distinctions. Standalone breadth is now additionally authorized under #29. |
| 18, 19: acceptance and declared laws | Many retained numerical packets, focused checks, source adaptations and prior independent reviews. | Final combined review, exact-head full checks, structural/functional diversity and applicable environment measurements remain incomplete. Tests do not establish predictive benefit. |

## Confirmed implementation and acceptance queue

These entries are grounded in inspected interfaces at the audit baseline. A gap in
a particular public path does not imply that all reusable numerical primitives are
absent. Reuse existing mechanisms before adding parallel implementations.

| Queue | Requirement and inspected evidence | Work remaining |
| --- | --- | --- |
| G01 | O30-02/03/05: `ObservationRequest` contains explicit frozen measurement, mask, conversion, imputation and target plans. `RecipeSampling` concerns source recipes, not a general observation hyperprior. | Retained per-task observation-regime sampling, shared preferences, sampled severities/rates and rare-regime support, with configuration/API/CLI/archive identity. Keep invalid combinations visible rather than silently retrying. |
| G02 | O30-03: latent MNAR accepts an explicit row vector and nonempty provenance string. | Automatic simulator-driver extraction and stronger row/source binding; a descriptive string alone is not authenticated latent provenance. Preserve learner/privileged separation. |
| G03 | O30-06: the pipeline has explicit supported ordering and schema checks. | Audit required interleavings and conditional compatibility, implement missing supported combinations, and measure joint regime coverage. The latest observation families are not all allocated in the V9 campaign. |
| G04 | T29-04/05: `DirectForestRecipe` has native class-label assignment and no returned class probabilities; recursive classification uses cyclic/iid label assignment. Fitted probability evaluators and native/logit primitives exist elsewhere. | Expose and verify the standalone probability-leaf/sampling and aggregation portfolio using shared primitives. Do not equate hard vote, probability mean, and boosting links. Verify which existing compositions already satisfy each case before adding code. |
| G05 | T29-05/07: `TreeEnsembleCoupling` chooses common versus independent member RNG streams; it does not set a continuous Pearson correlation. Size/template/weight priors already exist. | Continuous distinct-leaf dependence, structure-only coupling, shared fit/bootstrap populations and broader dependent feature/parameter priors, with explicit meanings and matched evidence. |
| G06 | M30-01/02: quotas, hierarchy, sampled Gamma mixtures, curricula, estimated-cost allocation and sealed-count coverage adaptation now have public paths. | Correlated outer preferences; difficulty/complementarity/measured-cost candidates; verified pilot-cost inputs and complete compute denominators. Coverage adaptation is not evidence that adaptation is beneficial. |
| G07 | T29-08/M30-03/04: exact content signatures, bounded near-duplicate comparison, source/observation failure stages and terminal accounting exist. | Full extreme-case packets, finer phase/cost accounting, measured regime and functional diversity, and equal-task/equal-compute displacement evidence. Near-duplicate compatibility can exclude most pairs; zero eligible pairs is not proof of diversity. |
| G08 | Delivery: campaign notebook defaults to V9 and pins `e483627`; newer policy APIs/CLI are later commits. | Refresh or supplement headless Colab policy use and verify local cells and interruption recovery. Hosted Drive/reconnect/GPU acceptance remains unexecuted. |
| G09 | Whole-source breadth: per-source audit documents and the 723-record extraction inventory coexist. | Finish a current atomic implementation/evidence ledger, explicitly resolve adaptations/unknowns, verify all required public workflows and the final combined head. No unlisted requirement is waived. |

## Evidence boundaries

The latest completed local full check at this audit is `6cdd806`: 6,697 passed,
one skipped, two warnings. Hosted `c2d704f` passed; hosted `42ae1d0` and the local
`dd1a930` check were still in progress. These are checkpoint facts, not current
branch acceptance. The exact receipts and earlier failures remain retained.

The adaptive numerical packet deliberately rejected five proposals in a teaching
fixture, then generated ten tasks under the resulting quotas. Its source seals,
replay and resume passed; this does not measure a natural rejection rate. The CLI
packet generated 12 tasks across three rounds, not a production run. Likewise,
V9's 1,376 declared cells do not prove coverage of every observation composition,
statistical diversity, or 100M feasibility.

Ignored `docs/evidence/issue-28-completion-audit/` retains issue snapshots and
fingerprints of inspected source files. This document adds no new scope exclusions.
The next implementation priority is G01, while G04/G05 require careful reuse of
existing tree/native-output machinery rather than duplicate evaluators.

## Later implementation checkpoints

The baseline queue above is historical. Since that audit, sampled observation
hyperpriors and simulator-driver binding have public request/CLI/archive paths
(G01/G02), including sampled policies composed with GP, population and intervention
lifecycles. Standalone probability-leaf forests supply Dirichlet, logistic-normal,
fixed and one-hot distributions with arithmetic/geometric/vote pooling (G04).
Commit `b9208f1` adds four shared-factor scopes for continuous nonnegative
latent-logit correlation (part of G05). See the current option-progress documents
for remaining composition, fitting and calibration qualifications.

The supplementary [policy notebook](../notebooks/generation-policies.ipynb)
and [guide](generation-policies-guide.md) expose these newer request examples and
cost/adaptive policies at that pinned source (part of G08). They supplement the
campaign; they do not extend its joint quotas automatically. The complete
atomic ledger, combined checks, production-scale evidence and hosted Colab
qualification remain open. No queue item is closed solely by this checkpoint.

The [tree/fitting atomic crosswalk](research/0028-tree-delivery-crosswalk.md) now reconciles 63 existing inventory records. Its component mappings do not close G09 or the remaining 660 records.

The campaign notebook now pins `94c5ee4` and defaults to V10, with 1,432 cells
and 2,864 pilot attempts. Its separate joint-observation demo selects the 56 new
cells. Local execution verified default and 100M planning, saved-plan continuation
from a fresh Python namespace, repeated resume, archive reload and a complete
four-stratum generation/seal cycle. This is not hosted runtime-reset evidence or
a full V10 generation run. The policy notebook uses the same source pin and adds
structure coupling and fixed/sampled forest resampling examples.

G06 now additionally has a [correlated outer-preference prior](issue-30-correlated-mixtures.md)
with shared Gaussian factors and retained replay/CLI custody. Difficulty,
complementarity, verified measured-cost feedback and paper-specific per-table
categorical selection remain separate work. The [source mixture review](research/0028-outer-mixture-contracts.md)
distinguishes fixed finite quotas from the source selection laws and preserves
unknown or unverified details instead of inventing them.

The [per-table categorical source runner](issue-30-categorical-sources.md) now
provides lazy task-addressed choices, grouped archives, selected-component
custody and retry/resume without redrawing the family. Paper-specific component
profiles and source mixture fixtures remain pending; matching weights alone is
not their completion criterion.

The [fresh TabICL-shaped population-tree constructor](issue-28-tabicl-construction.md)
now supplies source-family generation, CLI/coverage/categorical mixture use and
no-refit source binding. This advances I1 composition; its MLP branch and complete
70/30 source fixture remain pending.
