# Fresh TabICL MLP tables with logical source identities

`TabICLFixedMLPRequest` and `sample_tabicl_addressed_mlp` now construct a fresh
noncausal pure-MLP table, sample its class count before the mechanism, apply the
retained complete-table conversion, and preserve the whole chain in archives.
The guarded runner exposes this as `tabicl-fixed-mlp`; a bounded example is
[`tabicl-fixed-mlp-cpu.json`](../../configs/generation/tabicl-fixed-mlp-cpu.json).

```sh
python3 scripts/run_check.py r0 generate \
  --config configs/generation/tabicl-fixed-mlp-cpu.json \
  --out /tmp/r0-tabicl-mlp
```

Repeat the same command to resume. The example requests two independent source
tables, with two input features padded to four, 16 rows and eight context rows.
The carrier task is regression-shaped because the mechanism emits one scalar;
the table-owned class draw determines the emitted classification task. Set the
fixed request's `max_classes` to zero for regression. Logical group sizes and
execution ZIP group sizes are separate controls.

## Ownership and addressing

Freeze logical batch size B, group size G and subgroup size S in the request.
Effective sizes are `g=min(G,B)` and `s=min(S or g,g)`. For global table index t:

- Logical batch: `t // B`.
- Group within batch: `(t % B) // g`.
- Subgroup within group: `((t % B) % g) // s`.

Groups and subgroups can have truncated tails; neither must divide its parent.
The final requested output does not shorten a logical batch. Worker IDs,
execution shard sizes, run counts, output directory names and resume offsets
never enter stream keys. Construction seed and episode seed are distinct fields.
Each integer is encoded as two 32-bit words before `SeedSequence`, preventing
large values from erasing entropy-field boundaries.

Group streams own hyperlaws; subgroup streams own scalar/dropout realizations;
table streams separately own class counts, named architecture draws, weights,
noise statistics, root-model statistics, root selection, actual population rows,
activation parameters and conversion. The enclosing record validates the initial
snapshot of every stream against the logical address, then validates inner
construction replay and combined resource admission.

This global identity protocol is an **r0 adaptation**. The pinned source defines
batch/group/subgroup lifetimes but no shard-independent global task addressing:
[`_dataset.py` L541–741](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_dataset.py#L541-L741).
The class-count mixture is half binary and half uniform over integers two through
the declared maximum. The requested count survives conversion even if some
classes are unoccupied. Regression consumes no class-count draws.

## Explicit mechanism policies and compatibility

`sample_tabicl_subgroup(..., mechanism_policy="mix")` retains its original
70/30 MLP/tree behavior and exact serialized format. Explicit `"mlp"` and
`"tree"` policies preserve the scalar/dropout law but consume no family draw;
new version tags distinguish them. No mixed draw is retried until a desired
family appears. Five-engine before/after hash checks preserve the legacy mixed
records. This fresh constructor uses the explicit pure-MLP policy.

## Limits and remaining work

The request fixes row count, context count and feature count. It does **not**
implement the source's sampled shape laws, causal MLP geometry, the full tree
branch, the complete 70/30 source mixture, constant-feature removal, split repair,
or whole-table retries. Those remain separate generator requirements. Source
conversion uses its default optional settings here; the lower-level converted
recipe supports explicit conversion options. Group-scoped activation options and
all five NumPy engines are configurable.

The existing task carrier caps rows at 20,000, padded features at 256 and classes
at 100. Resource violations reject rather than clip or resample. Coverage
planning can allocate 100M task identities without constructing any tables;
that is not evidence of 100M throughput, storage feasibility or readiness.

Tests cover tail coordinates, all five stream engines, large-field collision
rejection, shared subgroup controls with distinct table draws, class-count timing,
regression no-draw behavior, raw-limit rollback, exact task decoding, JSON/ZIP
replay, source inspection and runner request matching. Full-check acceptance of
the latest source remains pending; hosted Colab and GPU execution are unrun.

The local correctness pilot generated two tables in 53.45 seconds on the retained
aarch64 CPU environment, including construction and replay-validation overhead.
Resume generated zero new tables and preserved both ZIP hashes. This tiny pilot
is not a production throughput benchmark; repeated validation and production
batching still need performance work before planning a 100M execution.
