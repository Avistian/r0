# Scoped immutable graph metadata costs

This extends the earlier numeric tuple optimization. Full construction/replay
validation remains enabled. Every serialized occurrence is charged, including
shared aliases. Cached subtrees retain a strong reference, numeric/storage/node
counts and height. They are reused only when every current limit fits; otherwise
the original traversal determines the first error. Mutable dataclasses and their
ancestors are not cached. A synchronous graph construction/replay owns the cache,
with at most 8,192 summaries; all references are released on return or error.
Small subtrees are not cached to avoid displacing expensive records.

## Finite evidence

Public geometry/tree fixture: 16 rows, 2 observed features, 3 nodes; seed streams
114/115/116/117; generated seed 19, task 7. Original scalar traversal from
`0600a10ee61a8b0956f8972c57f20e18e5961c2e`: 4,349,995 visits. Optimized:
152,545 visits, a 28.5x reduction. Both input/target byte hashes:
`8a10f2c11463e18d118ca4a909b86f9cd7dfad4778671dec1bc23857d57170ea`.
The baseline public test was RED only on its <200,000 visit threshold; its golden
arrays and exact budget/error test passed. This is a finite fixture, not an
all-family law proof. cProfile times were 21.28 seconds scalar and 9.48 seconds
optimized in separate local executions; instrumentation distorts runtime and
these are not production throughput measurements. The original scalar baseline
also predates numeric tuple aggregation, so this ratio covers both optimizations.

Reproduce the two tests with the repository verification environment:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -m pytest tests/priors/test_graph_record_cost.py -q
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python docs/verification/issue33-production/performance/profile_graph_record_cost.py --baseline
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python docs/verification/issue33-production/performance/profile_graph_record_cost.py
```

The baseline flag replaces only the cost walk, retaining current surrounding
code and validation. It requires the identified commit locally.

## All-family driver

`scripts/bench_family_speed.py` uses public family request, generation and archive
APIs. Each case is isolated in a subprocess, with a wall timeout and Linux RSS
monitoring at 50ms intervals (transient overshoot remains possible). It retains
refusals/errors/timeouts and hashes, stages, archive members and measured RSS.
Generation includes full validation. Successful-case median/p95 values disclose
the completed/attempted count. The current public receipt has no aggregate memory
estimate; this field remains explicitly NOT_MEASURED. Imports are excluded from
generation timings and included in process wall time. This driver writes ordinary
lossless archives, not an unimplemented bf16 format.

Example finite local census (no cloud execution):

```bash
PYTHONPATH=src python scripts/bench_family_speed.py --all-families \
  --sizes 256x16,1024x64 --seeds 3 --limits production \
  --timeout 120 --rss-mib 4096 --out outputs/family-speed.json
```

The 0.5-second target and full 48-family hash comparison remain unverified until
those workloads actually run. No production qualification is inferred here.

## Typed I2 follow-up and rejected broader scope

The accepted follow-up scopes only `sample_i2_typed_batch` and
`i2_typed_batch_from_dict`. The public test
`test_i2_outer_cost_scope_preserves_custody_arrays_and_budget_failures` in
`tests/priors/test_graph_record_cost.py` was RED at 139,275 cost visits before
these scopes and passes a <100,000-visit bound afterward. Its 256-row typed
fixture also checks the unchanged input/target hash, complete archive reopening,
rejection under a reduced caller budget, and rejection of altered archived row
identities. No decoded-record cache or reduced audit fraction was introduced.

A broader eight-decorator I2 candidate was tested and then narrowed. The six
alternating receipts `i2-scope-0-before.json` through `i2-scope-5-after.json` and
`i2-scope-summary.json` retain the negative result: on production catalog
`graph/source-i2`, seed 173, 1,024x64, generation plus full validation medians were
5.9001 s before and 6.0207 s after (+2.0%). This small difference is not evidence
of a useful speedup; timing noise is not separated from a possible regression.
All six array hashes, recipe hashes, source IDs, archives/member hashes and
source-tree fingerprints match. The catalog case is plain I2, so the retained
typed-only decorators do not affect that generation path. The earlier full-family
census remains representative of it.

`benchmark_i2_scope.py` preserves the paired diagnostic: its before variant
removes only the candidate's eight wrappers in memory, including by-value public
exports, while keeping all earlier metadata optimizations. The after variant
uses the candidate unchanged. To reproduce the rejected candidate from the final
typed-only source, first apply `rejected-i2-outer-scopes.patch` in an isolated
checkout, then run each variant in a separate process, alternating three pairs:

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
timeout 60 python docs/verification/issue33-production/performance/benchmark_i2_scope.py \
  before /tmp/i2-before.json
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
timeout 60 python docs/verification/issue33-production/performance/benchmark_i2_scope.py \
  after /tmp/i2-after.json
```

The companion patch is evidence of the rejected candidate, not an instruction to
restore those decorators in production. These measurements do not meet the
0.5-second target and do not establish an all-family speedup.
