# Fresh TabICL-shaped tree construction

`GraphConstruction` now accepts `topology="tabicl-population-tree"` with version
`tabicl-population-construction-r0-v1`. Each task identity constructs a fresh
architecture and fits its tree stages on actual parent values. This exposes the
existing [TabICL population helper](issue-28-tabicl-population-tree.md) through
ordinary CLI runs, fresh-source coverage shards and per-table categorical mixtures.
It does not turn the complete TabICL prior or its 70/30 mixture into a reproduction.

## Controls and ownership

The complete construction record contains `task`, `population`, `fit_rows`,
`noise_std`, `pre_sample_noise_std`, `root`, `raw_limits` and `engine`, as well as
its topology/version. `task` is a `LinearRecipe` describing row and target geometry;
it is not the generated mechanism. `root=None` selects the helper's Gaussian root.
Explicit joint, coordinate-law, sampled-coordinate-law and prototype roots use
the existing root decoder and must match the task feature width.

Four separate RNG streams own architecture, parameter laws, artificial fitting
targets and backend seeds. They are derived from construction seed, episode seed,
global task ID and a fixed versioned domain tag. All five supported NumPy engines
are available. Changing shard boundaries or restarting does not advance a shared
stream or change a task's fit. Every stage retains the existing pinned depth/count
prior, realized models, actual fitting inputs, raw draws and stream snapshots.

| Population | Fitting rows and identity |
| --- | --- |
| `batch-refit-reference` | All incoming task rows; same episode seed and task ID. |
| `support-only` | Incoming context rows only; same episode seed and task ID. |
| `independent-ancestors` | A separate ancestor population, using `(episode_seed + 1) mod 2**63` and the same task ID. `fit_rows` defaults to 128. |

The independent fit identity is always distinct from the query identity, including
at the seed boundary. It is an explicit r0 stream policy. Batch/support `fit_rows`,
when supplied, must equal the actual selected row count. Existing row bounds and
caller parameter/workspace/raw-draw limits apply; oversized requests are rejected
before backend fitting. No population is silently padded, truncated or retried.

The source-shaped architecture has one or two hidden stages of width 3–9 plus
an output stage. The first tree stage has no structural noise; later stages use
fixed or presampled scales. Regression/binary use one score channel; multiclass
uses the declared class count. The existing task adapters convert scores to targets.

## Run, save and resume

The saved example generates four fresh source datasets:

```sh
r0 generate --config configs/generation/tabicl-population-tree-cpu.json --out tabicl-trees
```

Repeat the identical command/output after interruption. Completed archives are
verified and skipped; uncommitted work may be recomputed. Do not change the source
controls, seed or run interval inside an existing output directory.

```python
import json
from dataclasses import replace
from pathlib import Path
from r0.modules import generation as g

request = g.request_from_dict(
    json.loads(Path("configs/generation/tabicl-population-tree-cpu.json").read_text())
)
plan = g.CoveragePlan(
    (g.CoverageStratum("tabicl-tree", replace(request, count=1)),),
    total=100_000_000,
    shard_size=128,
)
# Persist plan.to_json(), then execute bounded run_coverage_shard calls.
```

Planning samples a cheap architecture blueprint and admits worst-case node priors;
it performs no backend fit. Saved-request matching rebuilds that blueprint and
compares the full source specification, node prior records and initial streams.
It then uses existing frozen-model decoding and numerical validation. Matching
and resume never fit a new native model to decide whether an archive belongs to
this request. Changed construction seeds, noise laws or populations cannot adopt
old outputs merely because their tensor shapes match.

## Verification and remaining source work

The new adapter is checked against direct helper calls across five engines and
all three populations. Checks also cover context/full-batch input equality,
custom roots, three task types, planning with backend fitting disabled, changed
law/seed rejection, categorical-mixture archives and guarded resume. Twelve
before/after helper recipes across two engines, three populations and two task
types retain identical hashes after the shared-blueprint extraction.

The separate CLI packet retains four distinct source IDs and four distinct fitted
function records. Archive hashes remain unchanged on resume; saved source binding
and traces pass with native fitting disabled. Evidence is ignored under
`docs/evidence/issue-28-tabicl-construction/`. These are bounded examples, not proof
of distribution-wide diversity, full-check acceptance or 100M production capacity.

`I1.boundary.01` remains pending. A source-qualified MLP branch still needs to
compose its activation pipelines, masks, scalar laws, roots, noise and calibration
lifetimes. Relabelling a generic Xavier MLP would not close it. The historical
source selector lifecycle also remains qualified in the [mixture review](research/0028-outer-mixture-contracts.md).
Root hyperpriors, whole-source task conversion, historical backend defaults and
NaN-to-zero repair are not silently claimed by this constructor. Finite-input
rejection and frozen replay remain the existing explicit r0 adaptations.
