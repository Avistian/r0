# Per-cell shard sizes

`coverage-plan-v3` adds explicit per-stratum task counts per shard. Heavy families
can use smaller shards without reducing their total quota or changing the source
recipes. Unlisted cells use the plan's global `shard_size`. This is execution
geometry, not a new mixture weighting policy or a throughput guarantee.

```python
from dataclasses import replace

from r0.modules import generation as g
from r0.modules import priors as p

# Start with a fresh, not-yet-executed candidate plan.
base = g.generator_campaign(
    version="generator-campaign-candidate-v4",
    total=100_000_000,
    minimum_per_stratum=1000,
    shard_size=128,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
# Supply sizes qualified by measurements on your hardware. This illustrates
# the API; it is not a production recommendation for this cell.
key = base.strata[0].key
plan = replace(base, version="coverage-plan-v3", shard_sizes=((key, 2),))
report = g.planned_coverage(plan)
print(report["shard_limits"])
```

The report lists each cell's effective task count per shard, time guard and
archive-byte guard. Sizes are exact positive integers up to one million; unknown
or duplicate cell keys reject. The hierarchy and exact quota allocator are
unchanged. Global source-ID intervals are unchanged for the same allocation,
though shard indices and the plan identity change. A changed shard plan must use
a new output directory; it cannot be substituted into a running campaign.

The plan retains only the bounded cell overrides and computes shards lazily.
A 100M plan does not allocate a list of 100M tasks. Canonical serialization sorts
overrides by key. V1/V2 serialized documents and identities remain unchanged;
they reject nonempty overrides rather than silently ignoring them. V3 supports
both flat and hierarchical allocation.

Replacement rounds inherit per-cell sizes by default. Supplying the existing
`replacement_coverage(..., shard_size=N)` argument explicitly clears inherited
overrides and applies N to every replacement cell. Replacements still allocate
fresh IDs beyond the parent interval and preserve each cell's deficit.

Focused checks cover exact quotas and source-ID partitioning, uneven final
shards, malformed overrides, canonical reopening, 100M random access, actual
guarded generation/resume, changed-plan rejection and sealed replacement rounds.
Legacy campaign identity checks remain applicable. Raw logs are ignored under
`docs/evidence/issue-30-cell-shards/`; latest-head full-suite acceptance remains
pending.

The original two-task pilot found 23 cells whose linear projection exceeded a
time or byte guard at 128 tasks per shard. These overrides let measurements drive
an explicit plan; they do not certify any selected size. Larger seed samples,
failure tails, intended storage and hardware still need qualification. No
campaign preset or notebook source pin is automatically changed.
