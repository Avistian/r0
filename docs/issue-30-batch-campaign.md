# Actual-row graph populations in coverage campaigns

`generator_campaign(version="generator-campaign-candidate-v5")` extends V4's
196 cells with 48 typed graph cells. It preserves the earlier candidate versions.
The added cross product is eight function families (MLP, tree, discretization,
linear, quadratic, GP, EM and product), three task types, and first-pass versus
one-warm-up/second-pass emission. V5 therefore contains 244 declared cells.

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v5",
    total=488,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
assert len(plan.strata) == 244
assert sum(a.count for a in g.coverage_allocations(plan)) == 488
```

This constructs a plan; it does not generate datasets. Save `plan.to_json()` and
use `run_coverage_shard` and `inspect_coverage` as in the
[campaign guide](generation-campaign-guide.md). Preserve the same plan, output
directory and global task ranges when resuming. Requests use one dataset per
archive group, a 120-second shard guard and a 256 MiB archive ceiling. These are
operational limits, not guaranteed runtimes or measured peak memory.

Each added cell samples a new three-node Cauchy DAG and actual-row graph per task
identity. It has one categorical and one numerical feature, 16 rows and eight
context rows. Regression targets retain numerical captures; binary and three-class
targets retain native category captures. Seven categorical converter modes are
rotated across function families. This covers their marginal availability, not
all function/converter interactions. Gaussian root bases, Gaussian matrix priors,
latent widths 1–2, eight GP frequencies and bounded discretization controls are
explicit pilot choices, not the complete source hyperprior or a final production
mixture. Source-shaped operators and r0 allocation choices remain distinct.

The campaign freshness gate now admits both numerical and typed actual-batch
construction paths, including their warm-up option. Each constructs fresh private
streams from construction seed, run seed and task ID. Retained `BatchGraphRecipe`,
`TypedBatchGraphRecipe` and `WarmupBatchRecipe` populations remain rejected by a
plan requiring fresh sources. First-pass and warm-up outputs from the same graph
share a source ID; switching lifecycle cannot manufacture independent sources.
V5 assigns disjoint global IDs to cells, so its lifecycle cells draw different
graphs rather than reusing the same realization twice.

Weak/disconnected graphs and absent classes are not repaired. Numerical and
resource failures retain their original IDs and failure records. Use measured
pilot outcomes to assess realized coverage; neither 244 declared cells nor a
100M allocation proves distribution quality, throughput, storage capacity or
full #28–30 completion. The current pinned Colab notebook still selects V4;
V5 is available from a checkout containing this implementation, with a separate
output directory and immutable plan. Hosted Colab execution remains unverified.

Focused test and bounded-pilot evidence is retained under the gitignored
`docs/evidence/issue-30-batch-campaign/` directory. Earlier candidate allocations,
JSON plan replay, fixed-population rejection and guarded save/resume are checked
separately from broader resource and diversity qualification.
