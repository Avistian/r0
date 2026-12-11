# Motif snapshot fallback: evidence and early guard

The paired second-round benchmark retained identical arrays and provenance but
found a motif regression: median generation/validation increased from 5.721 s to
6.334 s for 1,024 rows, 64 features, seed 173. The tested production runtime was
`2918023de00f3e1cccb5a576c149041df30a7485` against
`e0f564bbc50ee9dfeb4c9430c4390e339db85d52`. The paired report was retained at
`/tmp/r0-generation-round2-paired/report.json` during this verification session.

[The public-API diagnostic](motif-snapshot-cap.json) confirms that this case
cannot reuse its expected plan under the existing snapshot budget:

| Quantity | Observed value |
| --- | ---: |
| Geometry constructions | 3 |
| Expected recipe, ASCII JSON | 10,204,001 bytes |
| Optimization snapshot cap | 8,388,608 bytes |
| Planned parameters | 1,026,432 |
| Planned working bytes | 966,916,496 |
| Raw draw records | 285 |
| Raw numeric values | 144,375 |

The snapshot encoder does work up to its cap, then falls back to the original
third construction. This establishes wasted encoding work; the diagnostic does
not attribute the entire paired timing delta to that work. Profiling ran beside
other verification jobs, so its wall time is deliberately unreported. The task
identity matches the paired result exactly.

## Implemented optimization-only guard — timing qualification pending

Before encoding a geometry plan, inspect its existing scalar admission estimate:
skip snapshot reuse when `planned_parameters > snapshot_cap // 16`.
For the current 8 MiB cap, this threshold is 524,288 estimated parameters and
catches the observed 1,026,432-parameter motif estimate in constant time. The
parameter estimate tracks numeric metadata rather than row-dependent working
memory. The existing 8 MiB encoding cap remains unchanged.

This estimate is conservative construction accounting, **not an exact JSON-size
bound**. The guard can skip plans whose snapshots would fit, forfeiting some
potential speedup. It only selects the original construction/matching path:
no rejection, changed limits, resizing, retry, distribution change or reduced
validation is allowed. Existing full replay and standalone matching remain.

A looser `snapshot_cap / 8` gate is 1,048,576 parameters and would **miss** this
observed case. The selected divisor is a heuristic, not a proven serialization
bound. A rigorous lower bound
from raw tuple lengths alone is too weak here: even three bytes per raw number
accounts for only 433,125 bytes and excludes duplicated derived records.

The public-seam regression fixture preserves all five original array hashes and
the recipe hash at this exact motif workload. It requires the original three
constructions (including independent replay and request matching) with zero
snapshot encoding calls. Existing production graph/lin and graph/em fixtures
continue to require two constructions and exact archived-reference equality.
The large fixture counts public constructor and JSON encoder calls directly;
it avoids instrumenting every scalar operation merely to check those boundaries.

Before declaring the performance regression resolved, compare the guard's
decision against actual snapshot sizes for the previously timed families and
rerun paired motif timing plus any newly skipped family. Until those checks
pass, timing qualification remains open.

## Reproduce the schema diagnostic

Use the retained runtime and an existing verification environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
UV_PROJECT_ENVIRONMENT=/absolute/path/to/existing/.venv \
python3 scripts/run_check.py python \
  docs/verification/issue33-production/performance/diagnose_motif_snapshot.py
```

The script uses public generation APIs and the emitted recipe record. It neither
imports private generation code nor changes the sampler or optimization budget.
