# Addressed source campaigns with sampled shapes

`TabICLSourceRequest` composes logical addressing, source shape options, family
policy and causal mode. `sample_tabicl_addressed_source` samples the addressed
shape and table class count, then constructs a causal MLP, noncausal MLP or tree.
The default family is MLP; explicit `tree` and subgroup-level `mix` policies are
also supported. A tree retains but overrides the causal flag as in the source.

The retained `TabICLAddressedSource` binds shape, shared group/subgroup controls,
class count and every inner RNG stream to the request and global table identity.
Outer metadata is reserved from caller resource limits before inner construction;
the effective inner budget is derived and checked during replay. Invalid or
unsupported shape outcomes are rejected without clipping or resampling. These
operational rejections remain distinct from source retry/filter semantics.

The CLI topology is `tabicl-source`. Its required fixed `task` field is a small
canonical planning placeholder, never an output table. Actual row count, context
size and feature count come from the retained shape record. Planning even a 100M
allocation does not sample shapes or construct mechanisms.

```sh
python3 scripts/run_check.py r0 generate \
  --config configs/generation/tabicl-source-mix-cpu.json \
  --out /tmp/r0-tabicl-source
```

Repeat the command to resume. The mixed example deliberately spans task IDs 4–7
under a small logical batch/group policy, exercising subgroup and batch
boundaries. Separate `tabicl-source-mlp-cpu.json` and
`tabicl-source-tree-cpu.json` examples use the same small shape domain. These
selected examples demonstrate integration rather than broad coverage. Saved
matching validates the complete dynamic request and identity without fitting a
new tree. Execution ZIP grouping and requested count do not change source draws.

NumPy RNG streams, float64 MLP evaluation and existing CPU tree settings remain
explicit adaptations. Generation currently requires CPU in this runner. Constant
feature removal, class-split repair, whole-table retries and optional filtering
remain separate work; source-validity acceptance is not claimed here. Broad
paper coverage, production throughput/storage, and hosted Colab/GPU evidence
remain outstanding.

The retained mixed CLI example produced four distinct source identities with
26, 26, 16 and 17 rows and active feature counts 3, 3, 5 and 5, each padded to
six columns. Two tables used causal MLPs and two used trees. Resume generated no
new tables and preserved archive hashes. The small selected run took 2.71 seconds
in the current environment; it is not a representative scaling benchmark.
