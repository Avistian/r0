# Xavier network campaign coverage

`generator-campaign-candidate-v7` retains V6's 372 cells and adds 56 explicit
Xavier cells, for **428 cells / 856 proposals at a two-proposal floor**. This
makes the initialization variants part of an allocatable campaign, rather than
leaving them only in a standalone example. V1–V6 plan identities are unchanged.

The new grid crosses seven architectures (dense, individual-sparse, block-sparse,
skip, residual, irregular and gated), Xavier normal/uniform, and all four existing
campaign shapes (small-context regression, binary, rare multiclass and wide-noisy
regression). Each cell selects exactly one architecture/law and samples fresh
network parameters for every source-task ID. Shapes retain their existing row,
feature, context, class-offset and noise settings. Hidden widths are 16/16;
output width follows task type. Root laws alternate Gaussian/uniform and
activation selection alternates homogeneous/heterogeneous tanh/ReLU/sine.

Xavier gain is one and `fan_in=False` avoids a second normalization. Each affine
map uses its actual input/output widths, including residual projections and gated
experts. Sparse masks are not additionally variance-renormalized. These are
explicit r0 composition choices; they are not an inferred paper mixture.
See [the initialization contract](issue-28-xavier-networks.md).

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v7",
    total=856,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
print(g.planned_coverage(plan))
# Persist plan.to_json() before running bounded shards in a fresh output directory.
```

The existing group → family → shape quota hierarchy applies. The new `xavier`
group receives its own share of residual proposals, so V7's total allocation is
intentionally different even though older requests stay unchanged. Explicit
minimums ensure both laws and all architectures/shapes receive proposals. Planning
100M IDs does not establish 100M successful, diverse, useful datasets.

## Verification

Nineteen focused tests passed across the Xavier and frequency campaign suites.
They check the complete grid, prior-request preservation, JSON plan reconstruction,
100M exact allocation and floors, all fourteen architecture/law pairs with fresh
mechanisms and exact replay, plus guarded generation/resume with archive checksums.
The previous six notebook-profile identities were independently compared against
the retained pre-change records and all matched.

A separate CPU census generated one task in every new cell (56 tasks), saved and
verified every archive, reloaded it and exactly replayed inputs, targets, scores,
context indices and query indices. This is a bounded direct-execution census,
not guarded throughput or a statistical diversity study. Raw program, records and
archives are gitignored under `docs/evidence/issue-30-xavier-campaign/`.

Latest-source full verification remains pending. The Colab notebook currently
pins V6-capable source `9f7dc93`; this V7 extension requires a newer checkout and
is not silently included in that pin. Gamma-category, independent-prototype,
edge-noise and newer observation variants still need separate campaign allocations.
All 428 cells have not been rerun together. Hosted Colab, large-scale resource
qualification and downstream model benefit are not established by these checks.
