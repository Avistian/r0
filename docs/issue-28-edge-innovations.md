# Gaussian innovations before parent reduction

The [TabPFN-v2 Methods](https://www.nature.com/articles/s41586-024-08328-6.pdf)
describe Gaussian noise at each computational edge (`P2.edge.07`). Adding noise
after a nonlinear multi-parent reduction does not implement that placement.
`sample_edge_innovations` retains independent Gaussian innovations after each
parent transform and before reduction. It compiles each transformed edge into an
explicit latent structural node, with a separate node for the logical reducer.

All seven existing reducers work: sum, mean, product, maximum, log-sum-exp,
weighted mean and a frozen neural reducer. An optional joint-parent member is
retained first, with no additional edge noise assigned to that joint mapping.
The original logical node's own noise and pipeline remain after reduction.
These reducer/joint choices are explicit r0 composition options, not a claim
that the paper used every combination.

The source must be an authored `FunctionalCausalRecipe` or
`ConvertedCausalRecipe` with version one. Categorical converters stay on the
remapped logical nodes. Inserted edge nodes have no category captures; their
noise enters the parent reducer before the logical node selects its categories.
Descendants continue to receive the selected converter representations, including
independently sampled embeddings.
A single-parent function needs no composition wrapper. A multi-parent node
must provide explicit parent-aligned transforms: an undivided joint function
cannot be silently reinterpreted as separate edge mappings. Original logical
readouts are remapped to the expanded graph. Expanded node indices and RNG
streams define a new construction; zero edge scales do not promise identical
rows to the original graph at the same seed. Latent edge nodes remain available
for inspection through the returned runtime graph.

## Scale law and persistence

`EdgeInnovationPrior` supports constant, uniform and log-uniform standard
deviations, shared across the graph, per receiving node, per edge, or per output
channel. These scale laws, ranges and sharing choices are declared r0
reconstructions. Constant laws require equal endpoints and consume no scale
draw. Uniform and log-uniform laws retain raw unit-uniform draws even for equal
endpoints. Gaussian episode innovations use the runtime's separate node streams.

The record retains the source graph, scale prior and realized values, raw scale
draws, before/after RNG snapshots, expanded runtime, and logical/edge index maps.
Decoding checks expansion geometry before restoring RNG state, then repeats the
complete scale construction. Public sampling commits its RNG only after final
record admission; failures after real draws roll back. Node count and identity
geometry are bounded before constructing identity matrices; final graph and
aggregate record limits are checked independently. These are conservative
admission checks, not measured process-RSS limits.

Task generation, archive decoding, exact replay, selected-row traces and episode
resplits retain the envelope. Traces validate a per-task construction receipt
against its source identity and actual initial RNG snapshot before inspecting
rows. The ordinary generation CLI can sample fresh scales for every task:

```sh
r0 generate --config configs/generation/edge-innovations-cpu.json --out edge-datasets
```

Repeat the command to resume. The example deliberately fixes its small source
graph while varying edge scales; it is not a broad training mixture. The local
pilot generated two tasks, then resumed with zero new tasks. Archive hashes and
all generated tensors/split indices remained identical, and both task traces
replayed. The two scale-construction snapshots differ.

## Verification status

Independent equation checks cover seven reducers with and without joint members.
Scale-law oracles cover five engines, three laws and four scopes; a separate
vector graph distinguishes sharing across nodes, edges and output channels.
Tests also cover post-draw rollback, invalid scales, node caps, recipe tampering,
archive replay, traces and resplits. Logs and pilot archives are ignored under
`docs/evidence/issue-28-edge-innovations/`. Full-suite acceptance remains pending.
Native-domain and arbitrary fitted-graph source envelopes
are not accepted by this constructor; this does not assert every composition
required by the broader issue has been completed.

The categorical example is `configs/generation/categorical-edge-innovations-cpu.json`.
It retains prototype captures on root and receiving nodes, a binary captured
target, and a numeric descendant of the selected embedding. Four independent
forward-equation cases cover max/product reductions and classification/regression;
seven more cases cover the existing converter modes. Combined with the earlier
edge checks, 92 focused tests pass. The categorical CLI pilot generated two tasks
without failures and resumed with zero new tasks; all arrays, splits, archive
hashes and selected-row traces replay exactly. Twelve complete functional-only
construction hashes match pre-extension commit `2506038` across all three scale
laws and four sharing scopes. Full-suite acceptance remains pending.

## Independent-source campaign admission

Per-task seed receipts alone do not establish fresh mechanisms. Coverage plans
with `require_fresh=True` now reject an edge-only construction when its scale law
is constant, its low/high bounds are equal, or every declared feature/target
readout is on a root node. In the last case, random scales on unused descendant
edges cannot alter the observed source task. The check applies to authored
functional and converted graphs, including named categorical captures.

These constructions remain available through ordinary generation, and coverage
plans can explicitly choose `require_fresh=False` for repeated row episodes.
No sampling record, equation or archive format changes. A nonconstant uniform or
log-uniform law on edges into a readout remains eligible for fresh-source plans.
This necessary check does not prove output identifiability, a diversity threshold,
or useful model-training coverage; downstream functions can still collapse values.

The regression case generates different input/target rows from two seeds while
showing that constant-law runtime mechanisms are exactly equal and consume no
scale draws. Six pre-fix probes reproduced erroneous 100M-plan acceptance.
The repair checks degenerate laws and unused edges in numerical and categorical
sources, exact fixed-plan JSON reconstruction, and fresh-law replay. Raw evidence
is gitignored under `docs/evidence/issue-30-edge-freshness/`.
Forty-five distinct focused checks passed (43 regression cases, then a 19-case
freshness rerun including two new feature-only variation probes). Those probes
keep targets identical under common row randomness while feature mechanisms vary.
Latest-source full-suite acceptance remains pending.
