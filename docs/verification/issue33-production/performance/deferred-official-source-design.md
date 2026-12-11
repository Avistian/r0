# Deferred official TabICLv2 source integration

Status: design review only; implementation deferred until the current generator
comparison is complete. These notes do not claim a working adapter, replay
qualification, or measured GPU supply throughput.

## Proposed first slice

Expose the pinned official `graph_scm` generator as an additional source with
fixed task dimensions, split, and class count. Preserve existing r0 generators.
Start with finite prepared export usable by the saved-data trainer. An explicit
context-managed worker session can subsequently serve online requests without
paying Python and library import setup for every dataset. Measure setup, native
generation, transport, validation, and consumer throughput separately.

Use a generation construction topology such as `external-tabiclv2`, intercepted
by source generation and request matching. Ordinary `controls['task']` can supply
the existing preconstruction task record. Validate configuration when the public
run request is constructed; do not fall through to generic recipe construction.

## Task and provenance contract

- Treat upstream processed features as continuous. Upstream transforms categorical
  codes, concatenates categorical/numeric columns, permutes, and removes constant
  columns. Proposal cardinalities do not describe the emitted column order.
- Preserve returned padded width and retain active width separately. Use the
  declared split and bounded integer class vocabulary. Classification targets
  require int64 and unavailable probabilities remain `None`.
- Validate all tensor shapes, finite values, dtypes, class bounds, row partition,
  and resource limits explicitly. `TrainingTask` alone does not provide complete
  validation for arbitrary external arrays.
- Existing saved-group loading reconstructs inputs as float64. Either canonicalize
  adapter inputs to float64 before identity hashing, retaining the upstream
  float32 hash separately, or deliberately extend the loader dtype contract and
  verify roundtrip equivalence. Do not silently change a hashed representation.
- Scores are a mandatory tensor but native latent scores are unavailable. A
  documented zero-width `(rows, 0)` tensor is a possible representation requiring
  public saved/online/training tests. Never fabricate oracle scores or probabilities.
- Bind source commit, dependency versions, full settings, derived seed, task ID,
  output hashes, and adapter version in a receipt. Internal mechanism inspection
  and oracle claims must explicitly remain unavailable. Receipt matching and
  independent numerical regeneration are different checks.

## Isolated worker lifecycle

The upstream generator uses global random streams. Keep imports and execution in
an isolated CPU subprocess; parent RNG state must remain unchanged. Derive and
reset Python, NumPy, and Torch seeds for each stable identity comprising construction
seed, episode seed, and task ID. Ordering, concurrency, retries, and checkpoint
resume must not alter a task's output.

Use explicit session ownership, bounded queues, and one supervised child per
worker. Avoid hidden global subprocess caches. Native retry loops need a bounded
deadline; timeout or memory exhaustion kills and restarts the child and retains
the failed task identity. Never silently replace or skip a failed task. Account
for process-tree memory where additional children are possible. Keep native
worker count and numerical-library thread limits explicit.

## Required public verification

Verify save/load and trainer consumption, deterministic regeneration, task and
receipt mutation rejection, no parent RNG changes, concurrent ordering, checkpoint
resume, clean shutdown, timeout, child failure, invalid/nonfinite replies, and
memory/transport limits. Keep dependency installation and optional upstream source
setup explicit. A CPU generation benchmark does not establish A100 utilization or
the disk reservoir needed for real training.
