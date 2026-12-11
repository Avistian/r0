# Online expected construction reuse

The online CPU producer retains an immutable snapshot of the expected recipe
selected from the request **before** generating the task. After generation it
compares the actual recipe against that snapshot. It does not derive its
expectation from the emitted task.

This removes one redundant construction for direct, per-task and dataset-family
wrappers around the four geometry constructors: geometry, attachment, motif and
chain-skip. Plain, pipeline and parent-composition geometry types are explicitly
allowed. Existing specialized fitting, retry, GP, I2 and other TabICL paths keep
their existing matching behavior. Catalog graph families can benefit when their
selected geometry fits the optimization's snapshot budget.

The priors facade also exposes `SampledPipelineGeometry` and
`SampledParentGeometry`, existing return types of the public geometry sampler.
This lets generation distinguish the audited realization types through the
public module boundary without importing private priors implementations.

The independent `construction.validate()` replay remains unchanged. It still
checks structural admission, retained RNG streams, raw records and equality to
a complete reconstructed graph before evaluation. Actual wrapper receipts,
observations, sampling records, seed and task ID remain checked. The public
`task_matches_request` entry point always reconstructs its expectation afresh.

Snapshots are bound to the complete effective request and task ID. A separate
context-local scope exists for each producer call, permits only one capture and
one consumption, and resets even on an exception. Changed numerical settings
and nonstandard Decimal/NumPy/default tensor contexts fall back to reconstruction.
No live generators, tensors or mutable receipt dictionaries are cached.

Each of the request and recipe snapshots is capped at 8 MiB of ASCII JSON.
Before encoding, plans with more than 524,288 estimated parameters use the
original reconstruction path. This constant-time heuristic uses the existing
numeric metadata estimate, not task row count or a new admission limit. It can
forgo reuse for some plans whose JSON would fit; the 8 MiB encoding cap remains
in force for plans that pass this preliminary check.
Encoding traverses dataclasses without making an unbounded deep copy. The cap
only disables this optimization: it neither rejects a dataset nor changes its
shape, controls, admission limits or distribution. JSON comparison also needs
temporary decoded Python objects; the snapshot size is not a total process-RAM
estimate. Producers release these objects after each call.

Run the public-seam regression and counterfactual checks using the existing
verification environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
UV_PROJECT_ENVIRONMENT=/absolute/path/to/existing/.venv \
python3 scripts/run_check.py pytest tests/generation/test_online_expected_plan.py
```

The checks cover exact task/provenance equality, the real production-family
wrapper, all allowed geometry shapes, full replay retention, altered records
and receipts, observation matching, lowered admission limits, task/request and
thread isolation, numerical-context changes, and bounded-snapshot fallback.
References are generated through public `run_generation` and `load_group` archive
entry points. Counterfactual corruption uses the public `TrainingTask` and
`SampledGeometryGraph` construction boundaries; no private generation functions
or cache knobs are patched. An observation request with more than 8 MiB of
declared provenance exercises snapshot fallback through supported public inputs.
Construction counts are deterministic work evidence, not latency or GPU
throughput claims. Target hardware throughput still requires the separate
producer/learner benchmark.
