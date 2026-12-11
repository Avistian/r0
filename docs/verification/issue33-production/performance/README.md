# I2 generation bookkeeping optimization

The user's downloaded TabICLv2 walkthrough reports a roughly 190× gap on a
1,024-row stage-1 experiment. Its raw scripts/results at
`/workspace/r0-tabicl2-check/` were unavailable here. The supplied December 10 ZIP
was a separate Colab learner-verification packet, not that comparison. Therefore
this evidence does **not** reproduce or close the reported 190× gap.

## Repeated, uninstrumented diagnostic

[summary.json](summary.json) is derived from the six retained before/after JSON
receipts. Baseline: `0600a10ee61a8b0956f8972c57f20e18e5961c2e`. One process, one
numerical thread, 1,024 rows × 100 features, two fixed I2 nodes, linear functions,
Gaussian roots, no feature categorization, binary target. The request uses an
explicitly elevated diagnostic admission envelope; this does not qualify default
limits or establish required physical RAM.

Order: before, after, after, before, before, after. Median sampling plus task
conversion: **10.5136 s before, 6.6764 s after (1.5748×)**. All six complete task
content fingerprints match:
`e8fd984e5d3a028fe0a9c9bf1aa79aad4d5f747589105dc11f789ef90bd86a3f`.
Import/startup and final fingerprinting are excluded from these generation times;
whole subprocess wall times are also retained. These timings apply to this
specific diagnostic, not all families or the original mixed TabICLv2 workload.

Changes preserve the recorded laws, draws, tensors, limits and archive fields:

- Within each categorical record validation, calculate each preference's exact
  rational cumulative masses once and still check every draw against them.
- Aggregate flat numeric metadata tuples only when all original depth/node/
  parameter/storage guards already fit. Otherwise use the original recursive
  walk, preserving the first failure and rejection boundary.

No replay/custody validation is disabled. No global mutable cache is introduced.
The profile still shows expensive repeated full custody reconstruction; a compact
training representation and further generation optimization remain necessary.

## Reproduce

Use the same installed dependency environment for both source checkouts and run
sequentially with one numerical thread. The helper is independent of the selected
source tree:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
PYTHONPATH=/path/to/source-checkout/src \
python /path/to/this/benchmark_i2.py /tmp/i2-observation
```

Run three times per side in the order above. Compare `content_sha256` before
comparing timing. The script's request and random streams fully identify this
fixture. `--profile` additionally writes a pstats file and prints cumulative
operator costs; those instrumented times are not throughput evidence.

`before-profile.txt` is the initial diagnostic profile. `categorical-profile.txt`
and `categorical.patch` describe the intermediate categorical-only optimization,
before numeric-row aggregation. Cumulative profile times overlap and must not be
summed. The initial profile made about 74M Python calls; the intermediate profile
made about 51M. Profiler overhead was substantial; use the six uninstrumented
receipts for the speedup above.
