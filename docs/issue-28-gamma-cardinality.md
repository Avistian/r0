# Gamma category counts in generated datasets

`GammaCardinalityPrior(shape, rate, maximum)` implements a rounded Gamma draw
plus an offset, addressing `P2.edge.04`. The
[TabPFN-v2 Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)
specify a rounded Gamma count with offset two, without supplying its shape/rate
or tie-breaking rule. Callers supply shape and rate. `nearest-even`, `floor`
and `ceil` are explicit choices; nearest-even is the default reconstruction.
Offsets above two are available as declared extensions.

The sampler draws `G ~ Gamma(shape, scale=1)`, divides by `rate`, applies the
chosen rounding rule, then adds `offset`. `maximum` is an operational cap in
2..1024: exceeding it rejects the draw, rather than clipping it or sampling
again. Zero from floating-point underflow and nonfinite values also reject.
Consequently, this is not a silently truncated Gamma distribution. A campaign
must retain rejected attempts in its normal failure accounting.

`SampledGammaCardinality` retains the complete prior, unit and scaled Gamma,
integer count, raw draw, and before/after NumPy snapshots. Supported engines are
PCG64, PCG64DXSM, Philox, SFC64 and MT19937. No Torch RNG equivalence is claimed.

## Typed graph integration

`GammaConvertedRequest` wraps an existing `ConvertedGraphRequest`. Its
`feature_priors` tuple has one entry per observed feature: a Gamma prior replaces
that feature's vocabulary with `category-0`, ..., `category-(K-1)`; `None` keeps
the template specification. An optional `target_prior` does the same for the
target. Counts are drawn in feature order, then target order. A sampled target
may have a different class count from the template; task type and labels come
from the realized typed graph. The existing class and calibration limits still
apply, so a target or nearest-center request must admit its declared maximum.

`sample_gamma_converted_graph` receives five distinct generators: cardinality,
named choices, raw mechanisms, calibration and fitting. It samples counts before
constructing the typed graph, and commits all five streams only when construction
succeeds. Failed downstream fitting or resource admission rolls them all back.
The envelope retains the original template, count receipts, resolved child
request, complete child construction and five initial/final snapshots.

Bounds on vocabulary metadata and envelope storage are checked before count
sampling; the existing child constructor applies its mechanism-specific admission
before materialization. Reservations are conservative estimates, not process-RSS
measurements. Decoding checks count arithmetic and exact child-request binding
before restoring streams, then requires complete numerical replay. Episode
resplits retain the source identity, draws and vocabulary sizes.

This composition exposes the existing nearest-center and softmax converter
catalogs. It does **not** relabel their independently fitted centers or descendant
representations as the paper's separately sampled prototype/embedding law.
The separate [prototype prior](issue-28-independent-prototypes.md) implements
`P2.edge.03`/`.05` with explicit reconstructed vector laws.
Nor does the count prior guarantee that every class appears in a finite table.

## CLI, resume and Colab

The small CPU example samples a categorical feature and target while retaining a
continuous feature. It opts into new construction streams per task:

```sh
r0 generate --config configs/generation/gamma-cardinality-cpu.json --out /tmp/gamma-data
```

Repeat the same command to resume. Use a persistent output directory in Colab,
following the [campaign guide](generation-campaign-guide.md). Install a source
revision containing this implementation; the notebook's older pinned revision
does not yet include it. No hosted Colab result is implied by local execution.

Programmatically, wrap a configured template without changing its converter laws:

```python
from r0.modules import priors as p

# template is an existing p.ConvertedGraphRequest with two observed features.
count = p.GammaCardinalityPrior(shape=2.0, rate=2.0, maximum=8)
request = p.GammaConvertedRequest(
    template,
    feature_priors=(count, None),
    target_prior=count,
)
```

The fixed-construction mode intentionally reuses one frozen graph. For a fresh
graph per task, use `generation.per_task_construction` as in the JSON example.
The Xavier CPU example also now uses this wrapper; its previous fixed seed was
valid for repeated episodes but did not deliver fresh mechanism draws.

## Evidence

Tests cover independent Gamma arithmetic, all rounding rules and five engines;
actual categorical schemas and targets; saved archive replay; original-row
traces; resplits; invalid counts; changed count/child records; resource caps;
aliased streams; and downstream failure rollback. The per-task trace check also
rejects altered construction seeds and source hashes.

The regression run passed 183 cases. The final 25-case Gamma suite adds a
snapshot-before-cloning check and strengthens real-child rollback, for 184
distinct cases overall. Pyright reports zero errors. The two CLI tasks retained
feature/target counts `[2, 4]` and `[3, 3]`; both replayed exactly, and resume
generated zero new tasks with unchanged ZIP hashes. The corrected Xavier example
also saved two distinct constructions and resumed without new generation.

Ignored `docs/evidence/issue-28-gamma-cardinality/` retains the initial fixture
failure, the CLI trace-metadata rejection and its repair, focused/regression logs,
two actual saved datasets, resumed execution and archive replay. These are author
checks of the implemented composition. They do not close full #28, establish
paper-wide sampling fidelity, or qualify a 100M production campaign.
