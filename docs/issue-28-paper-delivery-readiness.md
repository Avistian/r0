# Issue 28: paper components, runnable delivery, and remaining work

Audit baseline: `1fb9c29` (PR #162), on the reviewed-law promotion stack
#146 → #149 → #158. This is a proposed branch, not delivery to `main`.
The separate integer-bin law is in [#160](https://github.com/Avistian/r0/pull/160).
This audit reads the current accepted specification, source inventory, public
configurations, current APIs and their narrower evidence documents. It does not
re-extract every paper or certify all source options.

**Current conclusion:** useful configurable components and saved/online delivery
exist. Complete paper-by-paper generator coverage and learning-difficulty
qualification are not demonstrated. An inventory record with an evidence link is
not a fulfilled requirement; a successful tiny configuration is not all options
from that paper. No complete paper prior is marked exact in this audit.

## Evidence vocabulary

- **Exact component:** a stated mathematical operation matches a pinned source or
  explicit paper rule, within declared arithmetic conventions. This says nothing
  about full-prior assembly, historical checkpoint use or source RNG trajectories.
- **Adapted:** a named r0 reconstruction, runtime change, frozen-calibration
  replacement, selected authored setting or beyond-paper extension.
- **Unknown:** source algorithms/settings are undisclosed or the assembled
  source-to-output behavior has not been verified. A code-search hit does not
  resolve this state.
- **Not exercised here:** another documented public path exists, but this audit
  did not rerun it. This does not mean the underlying mechanism is absent.

## Corpus-to-delivery map

Source keys and versioned citations are defined in the
[source register](research/0028-source-option-inventory.md#source-register).
Config names below are under `configs/generation/`. Evidence links preserve
source disagreements and earlier checkpoint limits rather than silently replacing
those qualifications with the current successful sample count.

| Paper/source | Current components and runnable entry | Exact/adapted/unknown boundary and actionable remainder |
| --- | --- | --- |
| PFN | `network-pfn-initializer-cpu.json`; Beta bins in sibling #160. `exact-gp-cpu.toml` is a separate GP example. | Exact pinned integer conversion and Gaussian/mask distributions; NumPy RNG/runtime adapted. `PFN.function.03/.05/.06/.07` components do not assemble the selected BNN. Verify source depth interpretation, activation/noise/readout/root and preprocessing together; bind the stated GP hyperprior separately (`PFN.function.02`). Selected Table 5 settings/mixtures remain UNKNOWN. [Initializer evidence](issue-28-pfn-original-initializer.md). |
| P1 TabPFN-v1 | `network_source_hyperprior`, `network_source_innovations`, P1 masks and channel readouts; [ten network options](issue-28-p1-network-option-audit.md), [root audit](issue-28-root-option-audit.md). | Exact named scalar/mask operations coexist with paper/code placement variants and authored undisclosed noise/importance laws. Produce a complete public P1 configuration joining roots, masks, activation/noise placement, depth semantics and readouts; independently compare the assembled equations. `P1.root.03` stays undisclosed. |
| P2 TabPFN-v2 | Redirection topology, vector mechanisms, prototypes and native/converted readouts; [topology audit](issue-28-p2-topology-audit.md), [mechanism audit](issue-28-p2-mechanism-readout-audit.md). | Gamma-to-probability transforms, component allocation, prototype construction and direct-tree choices are named reconstructions. Assemble and save a P2-oriented mixed configuration and enumerate adaptations per component. Do not label the rooted-tree reconstruction the undisclosed density-changing DAG law. |
| I1 TabICL-v1 | `tabicl-retried-mix-cpu.json`, plus fixed/source MLP/tree configs; `TabICLSourceRequest` and source retry lifecycle. [Option audit](issue-28-tabicl-option-audit.md). | Pinned source components and explicit NumPy/float64/backend adaptations. Fresh mixed saved/online evidence below supersedes old claims that mixture/retry delivery is wholly absent. Still verify the complete option/lifecycle matrix, unsupported shapes, failure/retry prefixes and broad parameter ranges; four tasks do not cover it. |
| I2 TabICLv2 | `i2-proposed-geometry-cpu.json`; [proposal contract](generation-i2-proposals.md), function/matrix/root/pipeline audits. | Pinned proposal choices plus an authored geometry materializer and explicit finite resource cap. This public wrapper does not accept parent-conditioned or pipeline geometry envelopes. Qualify those separate public paths and bind their proposal/converter/shared-preference composition; do not call the tiny linear Gaussian example complete GraphSCM. |
| M1 MITRA | `mitra-cpu.json`, direct/recursive and population-forest paths; [23-option audit](issue-28-mitra-option-audit.md). | Eight fitted backend families and direct-forest mechanisms exist; backend parameters, category laws and conflicting prose/algorithm lifetimes remain explicit. Verify each required family and lifetime through saved and online delivery, beyond the one fresh config below. #29 owns standalone ensemble breadth. |
| M2 MITRA-v2 | Parent/geometry graph APIs, residual aggregators, fitted mechanisms and root/normalization components; [typed parent topology](issue-28-typed-parent-topology.md). | Component availability is not the chain-plus-skip source distribution. Build a public source-oriented chain/vector/residual config covering `M2.mechanism.01–16`; verify normalization/importance and all structural mapping choices together. Sample-axis temporal operations stay #39. |
| L1 LimiX | Parent composition, per-edge functions/noise, Xavier/He primitives and typed topologies; [edge noise](issue-28-edge-innovations.md), [topology assembly](issue-28-topology-assembly.md). | Authored topology/parameter choices remain adaptations. Bind `L1.graph.01–13` to one or more public configs with edge-specific networks/trees and each aggregation law; verify feature-distribution-scaled noise against actual parent populations. Solvability selection belongs #30, sample-axis convolution #39. |
| L2 LimiX-2 | Motif/rewrite topology APIs and composable function/root plans; [structural topologies](issue-28-structural-topologies.md). | Exact peer rewrite distributions/root/kernel catalogs are not established. Publish named reconstructed motif/rewrite configs with retained before/after graphs, per-option evidence for `L2.structure.01–24`, and explicit unknown catalogs/axis. A generic network Beta law alone does not close L2 parameter-hyperprior coverage. |
| F1 TabForestPFN | `tabforest-batch-cpu.json`; tree/fitting contracts and [tree crosswalk](research/0028-tree-delivery-crosswalk.md). | Batch lifetime and pinned source defaults are distinguished from frozen/independent adaptations and paper defaults. Fresh config delivery below does not verify every source setting or forest lifecycle. Follow #29's exact family/dependency matrix. |
| OP O-prior | Feature convolution, fitted/direct structural trees, GP-column DAGs and parent aggregators; [GP populations](issue-28-gp-column-populations.md), [convolution](issue-28-feature-convolution.md). | Components exist; no complete OP hybrid config was certified here. Assemble `OP.function.01–17` alternatives through the public runner, retaining GP-column versus GP-function and feature-axis versus sample-axis distinctions. Observation/selection policy is #30; temporal mechanisms #39. |
| TA TAFFY | Explicit scalar/typed hard/soft sampled interventions and matched/fresh comparisons; [policy contract](issue-28-sampled-intervention-policies.md). | Paper five-percent/non-label rules coexist with independent calibration, explicit soft-law reconstructions and matched extensions. Produce a public persisted environment packet for `TA.intervention.01–09` with unchanged-mechanism and fresh-noise numerical checks. Environment assembly/reweighting has a #30 interface. |
| A1 TabAbax | Cauchy/vector graphs, converters and category-frequency mechanisms; `frequency-graph-cpu.json`, [category audit](issue-28-i2-category-audit.md). | These are component/reconstruction witnesses. Bind `A1.structure.01–09` into a source-oriented config, verify cardinality/emission/encoding consistency, and preserve the three undisclosed catalog/description entries. |
| K1 Kumo Tabular | Shared categorical preferences, cluster/product functions, disconnected states and target reconstruction; [product analysis](research/0028-kumo-products.md). | Source-described operation components do not identify the historical I2 distribution or full Kumo recipe. Produce per-option saved mixed configs for `K1.structure.01–19`, including target-disconnected valid examples and alternative reconstruction mechanisms; keep selection in #30. |
| G1 TabFM | `spatial-dual-target-cpu.json`; [dual-target contract](issue-28-atomic-delivery.md#dual-target-table). | Explicit r0 dual-target mapping, not the undisclosed peer algorithm. Verify nonlinear/algebraic/mixed-type combinations `G1.structure.01–04`; retain shared-row and target provenance. |
| P3 TabPFN-3 | `high-frequency-causal-cpu.json`, `spatial-causal-cpu.json`, native typed categories. | High-frequency operation exists; spatial form is named reconstruction. Verify many-class supported workloads. Unnamed graph/combiner/category algorithms remain UNKNOWN; temporal/OOD policies cross #30/#39. |
| P25 TabPFN-2.5 | Shared disclosed components can be reused; no complete version-specific config certified. | `P25.unknown.01` unnamed broadened distributions need primary-source clarification or explicit user disposition. Generic breadth cannot close this entry. |
| P35 TabPFN-3.5 | Typed high-cardinality and feature-width capabilities; [bounded resource evidence](issue-28-network-resource-measurements.md). | Verify declared large-feature/high-cardinality combinations independently. `P35.unknown.01` unnamed algorithms remain UNKNOWN; grouped shifts cross #30/#39. |

## Fresh saved and online witnesses

At `1fb9c29`, six small CPU configurations were generated, their archives loaded,
and the same requests consumed through `generation.OnlineDatasetStream`.
Recipe/mechanism JSON, inputs, targets, scores and context/query indices were
compared exactly. Resume generated no new datasets. The accompanying
[receipt](research/issue-28-paper-delivery-receipt.json) retains config hashes,
archive hashes, counts and source-acceptance states. Archives remain local under
`/tmp/r0-paper-audit/` (PFN under `/tmp/r0-pfn-initializer-artifact/`); the commands
below reproduce them. Hashes identify the inspected artifacts, not portable
cross-environment RNG or ZIP byte guarantees.

| Config | Saved tasks | Source acceptance meaning |
| --- | --- | --- |
| `tabicl-retried-mix-cpu.json` | 4 | Source acceptance recorded; not a learning-difficulty certificate. |
| `i2-proposed-geometry-cpu.json` | 2 | Dataset acceptance unassessed; graph eligibility is not dataset quality. |
| `mitra-cpu.json` | 4 | Unassessed. |
| `tabforest-batch-cpu.json` | 4 | Unassessed. |
| `actual-typed-batch-graph-cpu.json` | 2 | Unassessed; an adapted actual-batch fitting witness, not a whole-paper config. |
| `network-pfn-initializer-cpu.json` | 2 | Unassessed. |

All online acknowledgements used `used_for_training=False`. No optimizer update,
useful difficulty, predictive benefit, GPU/hosted run or production throughput
is established. These selected tasks are delivery witnesses, not a diversity
estimate or the full valid/flagged/failed packet required by decision 18.

From the repository, substitute any listed config and a fresh output directory:

```bash
python3 scripts/run_check.py r0 generate \
  --config configs/generation/tabicl-retried-mix-cpu.json \
  --out /tmp/r0-paper-example
# Repeat the identical command to verify resume.
```

```python
import json
from pathlib import Path
import torch
from r0.modules import generation as g

config = Path("configs/generation/tabicl-retried-mix-cpu.json")
previous = {}
for archive in Path("/tmp/r0-paper-example").glob("groups/**/*.zip"):
    for task in g.load_group(archive):
        previous[json.loads(task.recipe_json)["task_id"]] = task
with g.OnlineDatasetStream(g.load_request(config), workers=1) as stream:
    for item in stream:
        saved = previous.pop(item.task_id)
        assert saved.recipe_json == item.task.recipe_json
        assert saved.mechanism_json == item.task.mechanism_json
        for field in ("inputs", "targets", "scores", "context_indices", "query_indices"):
            assert torch.equal(getattr(saved, field), getattr(item.task, field))
        stream.acknowledge(item.task_id, used_for_training=False)
assert not previous
```

For actual training, persist stream/model/optimizer/RNG state consistently and
acknowledge only the optimizer updates actually completed; see
[online source delivery](generation-source-streams.md). A cursor alone is not a
training checkpoint. Do not train on a known exhausted source candidate.

## Concrete completion queue

1. **Paper assembly:** turn the missing assembled/config evidence in the table
   into small source-oriented config/receipt changes, reusing current components.
   Verify exact IDs and meaningful alternatives; add code only after a specific
   unsupported composition is demonstrated. Defaults and source selectors matter
   as much as the list of available primitives.
2. **Disclosures and adaptations:** keep each named source discrepancy and unknown
   catalog visible. Seek source clarification or explicit user disposition for
   undisclosed items before claiming full coverage. Do not invent selected priors,
   mixture weights or probabilities from search grids.
3. **Difficulty:** inspect context-only difficulty descriptors and train/validation
   baselines on declared independent splits; measure easy/learnable/hard/degenerate
   regimes per family and composition. Generation success and source acceptance
   are separate. Diagnostic flags must not silently reject valid weak/disconnected
   tasks; any production filtering remains an explicit #30 policy with accounting.
4. **Inspection and diversity:** retain literal traces/intervention comparisons,
   valid/flagged/failed examples, across-seed structural and functional summaries,
   and filtering effects for each meaningful family/composition. A tiny success
   sample and inventory counts cannot substitute for this package.
5. **Supported workloads and environments:** expand measured CPU sizes/combinations
   from the existing bounded packets; report admission estimates separately from
   RSS and measured generation costs. Hosted/GPU checks and 100M execution remain
   unperformed; no cloud run is authorized by this audit.
6. **Combined review and delivery:** merge authority is separate. Review/test the
   actual combined proposed head, then distinguish merged-to-main from merely
   merged-to-an-old-feature-branch. Exhaustive CI acceptance, independent review
   and current-head evidence remain distinct from fast local checks.

The accepted [#28 specification](specs/0028-causal-network-generators.md) remains
the authority. This audit introduces no scope exclusion. UI/explorer work is #126;
core generation, source fidelity/adaptations, numerical inspection and required
backend intervention semantics remain generator obligations.

## Supplied research guide: additional leads, not verified source coverage

The user subsequently supplied `r0-research-implementation (2).html`
(SHA256 `99dd8bd3445bfc667dc98a99cce771fd42a84bb651ff92938a33347245953bd3`).
Sections 2.10, 3.3 and 3.12 were compared with the corpus and the #23 audit.
Its paper summaries, claimed measurements and recommendations are secondary
reference material. This addendum has not independently checked the primary
sources linked below, reproduced their results or adopted the guide's commands,
older workflow instructions or proposed production settings.

| Guide item | Current disposition and next action |
| --- | --- |
| Phase 2 APT and newest-paper RAD-TFM | Already tracked as `CORPUS.boundary.01/.02`, with #30/#36 adaptive-selection ownership. The guide adds no verified structural algorithm here. Investigate the exact adversary separately; real-domain alignment is not authorization for real-data training. |
| Newest-paper Two Is Enough | Already `CORPUS.boundary.03`, learner/architecture-dependent. It does not justify removing multiclass generator coverage. |
| Phase 2 [TFM-Playground](https://arxiv.org/abs/2606.29241) and [structural coverage](https://arxiv.org/abs/2609.06912) | Already `CORPUS.boundary.06/.05` and #23 C23. Apply the fixed-protocol and descriptor ideas to qualification after checking their primary definitions; reported descriptor/task counts are not r0 evidence. |
| Phase 2 [single-table task diversity](https://arxiv.org/abs/2511.09665) and [generalization/redundancy](https://arxiv.org/abs/2608.17957) | These titles are not named in the current #28 finite records. Treat as qualification leads: check whether multiple feature-target tasks per latent table and redundant-column diagnostics expose requirements beyond existing readout/diversity accounting. No additional algorithm or benchmark finding is accepted from the summary alone. |
| Newest-paper [Seldon model card](https://huggingface.co/Neuralk-AI/seldon) | Not found in the current #23/#28 source register. Primary-source extraction is pending: identify actual disclosed generator variations and immutable model-card/source revision, then map duplicates or add concrete new in-scope options. A model card's claimed performance is not generator proof. |
| Newest-paper [TabOmics](https://arxiv.org/abs/2611.15329) | Not found in the current #23/#28 source register. Check the paper's synthetic-prior construction and wide-feature sampling for concrete additional options; distinguish domain/architecture settings from new generators. Do not infer implemented wide-table source fidelity from generic dimensional limits. |
| Relational curriculum, RDB-PFN and PluRel references elsewhere in the guide | Relational schemas/connectivity/joins need the separately scoped relational work; the current flat-table witnesses do not demonstrate them. The existing corpus boundary points to #39–42. Their inclusion in the guide does not make the 18-source single-table map a complete project research map. |

The guide also highlights assembled shape, root, mechanism, readout,
postprocessing and filtering laws; that strengthens the assembly queue above,
not an assertion that the primitives are absent. Its short pseudocode rejects
valid easy/degenerate tasks by default. The accepted #28 contract instead
preserves valid weak/saturated/disconnected draws with diagnostics, and makes
selection an explicit #30 policy. Its redirection/preferential-attachment
shorthand must not erase the named distinction in the P2 audit. Older fixed
size/class limits and suggested probe counts remain reference settings or
experiment proposals, not new r0 caps or executed measurements.

Until these new leads receive primary-source extraction, the map remains coverage
of the recorded 18-source corpus with explicit additions pending. It is not a
claim that every generator mentioned in the supplied guide has been covered.
