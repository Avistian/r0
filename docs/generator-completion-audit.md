# Generator completion audit: issues 28–30

Original audit baseline: `dd1a930a695f4b1383a3b49ba4192f99b43b20cb`, 2026-11-29.
Current source reconciliation: `79715ee3503f664bebf9f1a9532270306fe05b09`.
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

## Current generator checkpoint

The tables below retain the original audit and its history. The following
checkpoint supersedes their stale statements about missing TabICL MLP/mixed
generation, retries and online delivery; it does not close the remaining rows.

- **I1 source composition:** dynamic causal MLP, noncausal MLP, tree and
  subgroup-owned mixed policies have public generation, CLI, saved decoding and
  inspection paths. Shape, class-count and shared group/subgroup laws are bound
  to logical dataset identities. See [dynamic source generation](research/issue-28-tabicl-dynamic-source.md).
  The old statement that the MLP branch and a 70/30 source fixture are absent is
  obsolete. Full historical checkpoint reproduction remains unproven.
- **Invalid candidates and retries:** constant-feature removal, class-split
  repair, up to 100 whole-table attempts, optional predictive filters and
  explicit exhaustion are integrated. Failed attempts retain their constructions
  and decisions; replay does not refit trees. A saved mixed pilot included one
  accepted dataset requiring three attempts. See [retry qualifications](research/issue-28-tabicl-retries.md).
  This does not establish that filtering improves downstream performance.
- **Acceptance denominators:** coverage reports separate committed artifacts,
  source-accepted candidates, exhausted candidates and recipes without a source
  acceptance contract. Accepted tag marginals and accepted-target remaining
  counts do not treat retained rejected artifacts as useful training datasets.
  Unassessed recipes are not automatically accepted.
- **Online delivery:** `OnlineDatasetStream` supplies the same generation
  requests without writing all tables to disk. Prefetch is bounded, rank
  partitions are deterministic, and progress advances only on acknowledgement.
  Sixteen focused checks cover saved-output equivalence, restart, partitioning,
  rejection handling and lazy 100M-ID planning. See [online generation](generation-online.md).
  The working-tree `OnlineCoverageStream` adapter now interleaves exact authored
  quotas, with bounded prefetch and resumable rank partitions. Twelve focused
  tests cover that adapter; a separate I2 integration check verifies offline
  equivalence and replay after changing worker count. See
  [online coverage](generation-online-coverage.md). The broad Colab notebook now uses this adapter; final-head acceptance
  remains pending.
- **Colab delivery:** the [source-stream notebook](../notebooks/generation-source-streams.ipynb)
  supplements the broad campaign and policy notebooks. It now pins `79715ee` and its
  offline and online data cells passed locally, including zero-new-work archive
  resume and replay of an unacknowledged streamed dataset. Hosted setup, Drive
  durability, a real runtime reset and GPU training remain unverified.
- **Full checks:** `25a155a` passed 7,561 tests with one skip and 57 warnings.
  Later full checks are running or queued; this is not final-head acceptance.
- **Measured adaptive signals (working tree):** a bounded local pilot now retains
  end-to-end timing, context-only probe diagnostics, acceptance denominators and
  a replayable adaptive-v2 update. Seventeen focused checks pass, including real
  saved pilots, exhausted candidates, failed attempts, query-label invariance
  and an independent arithmetic oracle. Costs include startup and archive I/O;
  difficulty/complementarity remain synthetic proxies. See
  [adaptive signal qualifications](generation-adaptive-signals.md).
- **Fresh campaign expansion (working tree):** opt-in V11 adds 180 I1/I2 strata
  for 1,612 total. Prior V10 requests remain equal; the allocation still sums to
  100M with every authored minimum met. Actual I1-tree/I2-linear generation,
  matching and traces pass, alongside existing campaign checks. This is not
  runtime evidence for every added cell. See [V11 coverage](generation-campaign-v11.md).

The working-tree I2 graph-proposal envelope now integrates sampled node counts
and optional inclusive-ancestor-overlap rejection before fitting with the public
API, CLI, saved decoding and inspection. A two-table CLI run completed and
resumed with zero new generation; both saved tables replayed with zero signal
and target error while fresh materialization was disabled. Four runner tests
pass, including online coverage and unacknowledged recovery. See
[I2 generation](generation-i2-proposals.md) for scope and limitations.
Existing Cauchy topology, structural motifs and graph rewrites must not be
relisted as missing primitives. The paper-source graph labels are distinct from
G03 in this audit table, which concerns observation composition. Complete
GraphSCM reproduction and parent/pipeline-wrapper integration are not established
by this implementation. Direct I2 CLI exhaustion now retains atomic checksummed
proposal sidecars; resume and inspection validate them before accepting a failure
as accounted for. Nested selection-wrapper failure retention remains outside that
contract.

The final integration batch also delivers:

- Ordered typed observation stages, with zero or one mask, through public APIs,
  CLI, offline resume and both online streams. Existing observation bytes remain
  unchanged. See [ordered observations](issue-30-ordered-observations.md).
- Shared synthetic fitting populations across compatible sibling DT/ET/RF/GBDT
  and XGBoost mechanisms, including outer resampling policies, saved replay and
  CLI. See [shared populations](issue-29-shared-fit-populations.md).
- K-means and farthest-point observation selection with explicit r0 settings
  and independent synthetic calibration. Native categorical-code distances are
  rejected rather than interpreted as ordinal. These selectors have public CLI
  examples but are not automatically allocated in V11. See
  [diversity selection](issue-30-diversity-observation-selection.md).

Other open work remains: the full observation/composition compatibility matrix,
qualification of remaining dependent-prior requirements, representative joint
diversity and resource measurements, and reconciliation of the atomic requirement
ledger. The implemented shared-population and measured adaptive APIs do not prove
every meaningful interaction or downstream benefit. The 100M target is not
qualified by a small pilot or
by merely constructing a stream with 100M identities. Unknown paper mixture
weights remain unknown; operational allocation weights are not a substitute for
undisclosed source laws.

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
