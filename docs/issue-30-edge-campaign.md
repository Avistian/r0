# Edge-noise campaign coverage

`generator-campaign-candidate-v9` retains V8's 704 cells and adds 672 edge-noise
cells: **1,376 total cells / 2,752 proposals at a two-proposal floor**. V1–V8
retain exactly the same serialized plans as before this addition.

The added grid crosses seven reducers (sum, product, mean, max, logsumexp,
weighted and nonlinear MLP), four scale-sharing scopes (shared, node, edge and
channel), uniform/log-uniform scale laws, numerical/typed graphs, regression/
binary/three-class tasks, and two size regimes. Every cell has a nonconstant
scale prior and edges feeding a declared readout. Constant/equal-bound laws remain
available for explicit repeated-row generation, but do not qualify as fresh-source
campaign cells; see [the admission check](issue-28-edge-innovations.md).

## Declared reference graphs and variation

The small regime has 32 rows, 8 context rows, latent width 2 and scale bounds
0.01–0.3. The broad regime has 128 rows, 32 context rows, latent width 3 and
bounds 0.01–1.0. Both have two observed features. Two root nodes feed a parent
composition node and a downstream readout. Roots are Gaussian in the small
regime; the second root is uniform in the broad regime. Broad graphs also have
a joint parent function as the first reducer member. It does not acquire its own
additional edge innovation, matching the expansion contract.

The matrices, centers and embeddings are fixed authored reference values.
**Freshness here comes from sampled edge scales**, not resampling the entire base
graph. Every declared parent edge gets Gaussian innovation after its transform
and before reduction. The downstream readout edge is also perturbed. Shared and
node scopes therefore remain different: there are two receiving nodes. Channel
scope can vary coordinates within a latent vector.

The MLP reducer has a linear map followed by tanh with frozen normalization.
Its normalization uses a deterministic independent 32-row reference grid and a
fixed shift RNG; it never fits on generated/context/query rows. It is not refitted
when edge scales change. Weighted reducers use explicit positive weights; these
reference choices do not reproduce a paper's full sampling law.

Typed graphs have one three-category feature and one numerical feature. They
retain independent center/embedding roles at the root and composition node.
Classification reads the composition capture; regression reads the numerical
descendant of its categorical embedding. Numerical graphs use ordinary frozen
vector scores and the task adapter. Declared classes need not all appear in a
finite task; no rejection or balancing is added for missing classes.

The `edge-noise` group gets its own share of the existing group → family → shape
allocation. Floors guarantee proposals for every listed cell, not successful or
statistically diverse outcomes. Gamma-count/sampled-prototype edge composition
is not implemented by this authored-source grid; those remain separate V8 cells.

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v9",
    total=2752,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
print(g.planned_coverage(plan))
```

Persist the plan before bounded shard generation in a fresh output directory.
The default-limit V9 JSON is 5,855,284 bytes, within the existing 8 MiB cap.
The API's default version stays V1 for compatibility; select V9 explicitly.

## Evidence and limits

The edge-campaign and edge-freshness suites passed 65 focused tests. They cover
complete allocations and 100M floor arithmetic, JSON reconstruction, 42 numerical/
typed reducer/target cases with distinct retained runtime scales and exact replay,
nonlinear reducer behavior, and guarded numerical/typed archive resume.

A separate one-task-per-cell CPU census saved and verified all 672 added cells
with zero failures. Reloaded inputs, targets, scores and context/query indices
replayed exactly. Fourteen selected cases also passed repeated-row traces.
Raw programs, archives and results are gitignored under
`docs/evidence/issue-30-edge-campaign/`. This is direct CPU coverage, not a guarded
throughput benchmark or a statistical diversity study. All eight older campaign
factories produced unchanged plan JSON against the committed pre-change factory.

Latest-source full checks, the full 1,376-cell combined run, hosted Colab and 100M
capacity remain pending. The notebook now pins `e483627` and selects V9 by
default. See [notebook validation](generation-campaign-validation.md) for its
execution scope. Newer observation families still need explicit allocations.
This does not close the full #28–#30 scope.
