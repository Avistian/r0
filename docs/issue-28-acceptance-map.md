# Issue 28: requirement-to-delivery acceptance map

Authority is the [accepted specification](specs/0028-causal-network-generators.md),
including its later scope amendment, and the live issue captured on December 3.
This map addresses the nineteen accepted decisions and the ticket's numerical
review requirements. It does not replace them with a count of implementations.
UI/explorer presentation belongs to #126, temporal mechanisms to #39, and actual
foundation-model training benefit to #33/#36. Headless inspection and artifacts
remain here. Source-undisclosed laws stay named `UNKNOWN`; authored variants are
not exact paper priors. GPU/hosted execution is not silently waived.

## Accepted decisions

| Decision | Delivered public contract and retained verification | Current boundary |
| --- | --- | --- |
| 1: broad source-option coverage | [Exact option ledger](https://github.com/Avistian/r0/pull/221), immutable original IDs/source locations and per-option component scopes; [family evidence join](https://github.com/Avistian/r0/pull/264). | The ledger is relative to the extracted corpus. It distinguishes exact laws, adaptations/extensions and undisclosed details; its count is not an algorithm count or whole-paper equivalence. |
| 2: shared creation/delivery | `generate_task`, generation requests/CLI, `run_generation`, archives, `OnlineDatasetStream` and deterministic cursor resume; [source streams](generation-source-streams.md), [current guide](generation-online-colab.md), native-vector/categorical cross-composition packet in PR275. | UI moved to #126. Hosted runtime execution is separately qualified. |
| 3: valid weak draws, failures and explicit filters | Public task diagnostics preserve valid constant, saturated and disconnected cases; source-quality policies are explicit opt-ins. The family census retains all sampled tasks and independent zero/saturated controls, failures and a report-only before/after inspection view. | Diagnostic view exclusion never deletes an archive or counts as source/production acceptance. Backend exceptions retain failures, rather than inventing source retry rules. |
| 4: broad graph structures | Forward/layered/redirection sampling, Cauchy topology, attachment extension, hierarchical motifs/rewrites, disconnected/hidden/nuisance profiles; exact structural-law tests and the [qualification join](https://github.com/Avistian/r0/pull/264). | Motif/rewrite selection probabilities remain authored where source laws are undisclosed. The new family census measures a finite across-seed sample. |
| 5: composable mechanisms and parent aggregation | Frozen function/activation records, joint and parent compositions; [activation equations](https://github.com/Avistian/r0/pull/173), source-function numeric witnesses, parent child/joint/reducer custody and domain guards. | Each primitive has declared domains; no silent finite-moment or logarithm repair. Full source mixture settings are not inferred from primitive availability. |
| 6: standalone sampled networks | `NetworkSamplingRequest` and `NetworkRecipe`: seven presets, explicit masks/skips/gates, architecture and weight/activation controls; [structural networks](issue-28-structural-networks.md) and initializer/noise witnesses. | These weights are sampled, not trained. Across-seed family evidence is distinct from forward-equation and source-initialization proofs. |
| 7: observation/target roles and leakage | Typed topology/observation selectors and functional/native readouts; public role/channel tests distinguish ancestor, descendant, common-cause and disconnected prediction, target leakage and near-copy diagnostics. | Observational descendants are not automatically leakage. Held-out target exposure remains a contract failure. |
| 8: workbench | Public numerical `explain_generation`, row inspection, response slices and retained edit/intervention records remain usable headlessly. | Interactive editing, overlays, diagrams and browser evidence transferred to #126. |
| 9: hard/soft interventions | Public causal/typed interventions, fixed/fitted/population lifecycle adapters and retained literal examples; numerical packets PR248/256 and the public recipe proof map PR180. | Advanced automatic nested policy workflows follow the explicit #126 amendment; baseline hard/soft matched/population behavior remains here. |
| 10: vector/channel behavior | Native vectors, channel readouts, dimension-changing functions and residual mechanisms; channel/edit packet PR256, typed batch PR234 and fresh vector quality PR271. | Logical categorical variables are distinguished from encoded state channels. These are bounded supported compositions, not a Cartesian product promise. |
| 11: independent/shared preferences | Local/global/meta joint sampling, categorical/parameter preference records, source function/converter/activation catalogs (PR246/263), network hyperpriors and retained replay. | Generator hyperpriors remain distinct from the #30 production mixture. |
| 12: fixed calibration | [Fixed query lineage](issue-28-fixed-calibration-query-lineage.md), [calibration scope](issue-28-calibration-scope-checkpoints.md), archived learned native/converted replay and explicit batch-dependent source reference versions. | Query rows/labels do not refit frozen mechanisms. Batch-reference recipes retain their named row-owned limits; pipeline calibration remains fixed through explicitly supported interventions. |
| 13: roots, noise and matrices | [Exogenous verification](issue-28-exogenous-verification.md), source-root numeric packets, Gaussian/sparse/factorized/kernel/transformed matrices, signal-dependent structural noise and nonzero network innovation oracles. | Finite-moment compatibility and numeric overflow refusals stay explicit. Added observation noise remains #30. |
| 14: matched/population comparison | Matched noise/row identity, unchanged mechanism checks, population draws, edit/channel numeric packet and typed intervention proofs. PR272 protects all target nodes while retaining vector geometry and pipelines for whole-function redraws. | Mechanism editing and observational conditioning are separately identified; no unconditional promise to preserve changed exogenous domains. |
| 15: workload and resource contract | [Measured CPU sizes/resources](issue-28-network-resource-measurements.md), 512-row/100-class typed cases, 20K-row and 256-feature cases, opt-in 60K source cases PR245, lazy exact-ID 100M planning and resume. | No maximum Cartesian product or actual 100M execution is promised. The caller-limit defect found by the family census has a separate focused fix; GPU throughput remains unmeasured. |
| 16: genuine binary/categorical variables | Native causal/vector state and typed converters, categorical targets, declared vocabularies, schemas, archive/export and descendant/intervention numeric packet PR178. | Native variables and probabilistic target adapters retain distinct semantics. General latent-variable posterior integration is not claimed. |
| 17: structural tree functions | Direct/oblivious and fitted DT/ET/RF/GBDT/XGBoost functions, shared fit populations and node-placement archive census; [atomic delivery](issue-28-atomic-delivery.md), #29 tree-option reconciliation. | Standalone tree/ensemble breadth is owned by #29; direct random structures do not substitute for fitted source trees. |
| 18: inspectable acceptance evidence | Retained numerical mechanisms, worked causal/noise equations, interventions, all-preset saved/replay cases, candidate census/filter view, resource packets and independent combined verification. PR275 records exact-head 03c2c74 full/fast checks. | GPU/hosted verification is still an explicit environment gate; CPU tests do not establish it. No downstream superiority claim. |
| 19: explicit ranges/limits and review | Versioned public requests preserve parameter ranges, distributions, diagnostics, numerical domains and resource ceilings; source-qualified receipts and independent reviews name their exact finite scope. | Authored exploration profiles remain distinct from published reference settings. Temporary admission caps are not permanent architecture ceilings. |

## Ticket review items

The candidate packet retains sampled equations and mechanisms in each archive,
selected original-row traces, and a 17-point network response slice for each
architecture. Its per-seed rows expose depth, edges, connected components, score
dispersion, diagnostic flags, resource/refusal outcomes, phase costs and archive
hashes. The literal zero and saturated controls demonstrate that valid weak
outputs are kept; a declared-budget refusal is separate from task usefulness.
Every sampled archive stays saved before the inspection view is evaluated.

Existing worked causal/noise and intervention packets constrain arithmetic; the
new census constrains accounting and observed variety. Neither replaces the other.
A report with zero eligible pairs or identical structures is reported as such,
not promoted to evidence of diversity.

## Acceptance status

The first census run found a real implementation defect: legacy causal-v1/v2
archives ignored stricter caller limits. That defect is not reclassified as a
source unknown. Its retained RED/GREEN public decoder evidence and separate fix
must be integrated before the final packet/closure receipt.

The [finite CPU packet](issue-28-family-census.md) now records 204 sampled tasks,
34 valid weak controls and 17 expected budget refusals on resource-fix head
`adbca61198a8ed92fb2ece473aa87e81dd1d67f9` ([PR276](https://github.com/Avistian/r0/pull/276)).
Independent integration verification remains a separate required receipt. GPU/hosted status requires
actual execution or an explicit user scope decision; it remains pending here.
This document does not itself close the GitHub issue or authorize a merge.
