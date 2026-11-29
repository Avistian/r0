# V4 direct-forest campaign coverage

`generator-campaign-candidate-v4` retains the V3 portfolio and adds 24 direct-forest
cells, for 196 total. The added group crosses the prose/Algorithm 4 class rules,
frozen/per-row forest lifecycles, numeric/mixed features and three task types.
Earlier campaign versions remain unchanged. The default API selector remains V1;
V4 is an explicit opt-in and needs a new output directory.

| Lifecycle | Task | Rows / context | Features | Maximum depth / estimators |
| --- | --- | --- | --- | --- |
| frozen | regression | 128 / 64 | 3 | 5 / 3 |
| frozen | binary | 128 / 16 | 5 | 4 / 4 |
| frozen | 5-class | 256 / 32 | 8 | 6 / 4 |
| per-row | regression | 32 / 8 | 3 | 2 / 2 |
| per-row | binary | 16 / 4 | 5 | 2 / 3 |
| per-row | 5-class | 16 / 8 | 8 | 3 / 2 |

All use minimum depth one, terminal probability 0.2, initial split intervals
`[-3,3]`, and explicit smallest-class majority ties. Regression leaves have mean
zero and standard deviation one. Numeric inputs are Gaussian; mixed inputs draw
a categorical fraction from `[0.2,0.8)` with positive-geometric cardinalities and
uniform category masses. These settings are authored r0 coverage choices, not
recovered hyperparameter distributions or paper mixture weights. No additional
missingness is attached. Each source task gets fresh features and forests.

Per-row reference tasks retain a different forest for each original row. Their
smaller shapes reflect the multiplied construction and provenance cost; they do
not pretend to be one frozen target function. The wrapper rejects configurations
outside the combined forest/feature budget instead of dropping trees or rows.
See [the task contract](issue-28-direct-forest-tasks.md).

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v4",
    total=392,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

The new cells retain 120-second shard guards and 256 MiB archive ceilings.
They join the hierarchical allocation as a separate `direct-forest` group. A
100M proposal plan reserves each cell's minimum before allocating the remainder;
that arithmetic does not prove 100M completed tasks, sufficient storage or a
particular runtime. Larger shards need their own guard qualification.

Focused checks cover all 24 combinations, JSON plan reopening, 100M allocation
with per-cell floors, guarded generation and zero-new-task resume. The existing
V2/V3 checks remain green, and V3 was compared byte-for-byte with its earlier
sealed pilot plan. Evidence is ignored under
`docs/evidence/issue-30-direct-campaign/`. Full repository and scientific/diversity
qualification remain separate. The Colab notebook selects this profile explicitly and pins its generator revision.
Its older profile selectors remain available; use their original revisions for
existing campaigns.

The full V4 pilot met all 196 two-task quotas in one round: **392 proposals,
392 committed datasets, no rejections**, 80,256 rows and 392 distinct exact
observed-content signatures. All saved tasks reopened. Elapsed time including
sealing/audit was 337.67 seconds on local ARM CPU with one numerical thread.
This is not a throughput guarantee. The per-cell cost measurements and
[100M sensitivity analysis](generation-scale-measurements.md) identify substantial
compute/storage requirements and unqualified production shard guards.
