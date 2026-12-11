# U5a: direct compact input packing

The prepared and rolling training CLI now defaults to direct compact-array input.
It skips scalar `Episode`/`Row` construction and the repeated scalar predictor-view
validation, then packs numeric, categorical, state, kind and context-target tensors.
Public source constructors keep their prior scalar defaults; opt into
`tensor_path=True`. The CLI's `--no-compact-tensor-path` selects the scalar reference.

This implements the U5a path from the user's v4 report. It does not implement U5b
padding buckets, U5c optimizer changes, U5d compilation, or establish GPU occupancy.
The reported 1.5 ms continuous-only prototype was not available locally to replay.
The complete implementation here retains validation and exact reference reductions.

## Paired measurements

One CPU numerical thread, 1,024 rows × 64 features, half context, regression,
seed 33, 21 alternating scalar/direct pairs per fixture. Files are warm/local;
imports and fixture creation are excluded. Each interval includes NPZ read,
array/schema/target validation, immutable input ownership, context fitting and
CPU tensor construction. Prior outputs are retired outside the next interval,
so one path is not charged for destroying the other path's objects.

| Fixture | Scalar read/view/pack median | Direct median | Speedup | Direct median including checksum |
| --- | ---: | ---: | ---: | ---: |
| Continuous floats | 79.348 ms | 5.831 ms | 13.6× | 6.263 ms |
| All six feature kinds with missing values | 128.203 ms | 15.150 ms | 8.5× | 15.547 ms |

Every direct observation was faster than every scalar observation. All five tensor
byte hashes and complete preprocessing records match exactly in all 84 timed
trials. The standalone public `read_packed` also matched the scalar reference.
Raw [continuous](continuous.json) and [mixed](mixed.json) records retain read,
view, pack and checksum timings separately. This standalone checksum measurement
does not include the source's entire queue/journal/receipt overhead.

**The 5 ms median acceptance target is not met on this host.** Continuous direct
observations ranged 4.704–7.033 ms; mixed observations ranged 12.581–17.102 ms.
Do not substitute the fastest observation for the median or infer GPU throughput
from these CPU microbenchmarks. The measured improvement is retained under the
user's better-than-previous criterion; sub-5 ms qualification remains open.

The first exploratory timing drivers retained the previous iteration's output
across the next assignment, charging some opposite-path teardown to that interval.
Those local diagnostic results are superseded by this explicit timing boundary,
not combined into its paired estimate. The scalar implementation itself is unchanged.

## Correctness and integration

- Exact tensors and preprocessing records match the scalar oracle for all **48
  production families** at the declared small **16 × 3 regression** fixtures.
  This is broad fixture coverage, not large-shape performance evidence.
- Typed tests cover categorical frequency/lexical ties, rare/unknown labels,
  dictionary aliases, ordinal order, all-missing context, missing queries,
  timestamps with large exact integers and mixed float/int minima, subnormals,
  finite extremes, signed zero, saturation and context-only fitting.
- Inference views contain no query targets or full-episode back-reference.
  Public model packing/forward reject full episodes. Input payloads own immutable
  bytes; exposed array header changes cannot mutate the validated carrier.
- Scalar and direct singleton/batched predictions and gradients match. Shared
  trainer updates produce identical model and optimizer states. Compact and
  rolling checkpoint/resume reproduce uninterrupted task IDs and exact states;
  rolling also verifies checkpoint-gated reclamation.
- Corrupt schemas, tags, dictionary references, class labels and row identities
  remain rejected. Source hashes, inventory verification, bounded queues, pending
  batches, acknowledgements and recovery rules remain in force. Failure evidence
  stays JSON-safe and does not acknowledge the failed update.

Feature arithmetic is vectorized, but correctly rounded sorted `math.fsum`
reductions, scale-before-sum, exact integer timestamp subtraction, saturation and
regression target normalization remain. An independent adversarial audit supported
unsorted `fsum` under particular CPython IEEE assumptions; the optimization was
not adopted because the repository's runtime contract is broader.

## Reproduction and identity

The [environment record](environment.json) binds the measured dirty working tree
at base `0c0bc241`, including the exact runtime `src/**/*.py` implementation digest:
`640caf5d8222efd4866fa25c8136809f024aaad0fb261296bfe304aa8d8652cc`.
The implementation was unchanged across measurement. Subsequent documentation
changes do not change that digest. The exact executed driver is retained as
[executed-benchmark.py.txt](executed-benchmark.py.txt); the current repository
script differs only in formatting from that executed version.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/benchmark_compact_packing.py \
  --out /tmp/r0-u5a-fresh --repeats 21
```

This creates two deterministic fixture archives and raw JSON outside the checkout.
Use a fresh destination. Install nothing during measurement and avoid concurrent
CPU work. Run the same command on the intended CPU allocation before treating a
host-specific millisecond target as qualified.

## Final verification

`make check` passed on the U5a implementation at base `0c0bc241`: **4,591 passed,
1 skipped, 6 deselected**. Static checks passed. The two intentional NumPy
header-mutation warnings and existing sklearn warning are retained in the
[full check log](check.txt). After integrating Modal source-archive fix `cecb4fc4`,
all **32 Modal boundary tests** passed again in the combined checkout; see
[combined integration output](modal-integration.txt).

`make smoke` then passed on that combined source: **211 updates**, exact recovery,
14.258694 charged seconds and 543,547,392 peak process-tree bytes. The
[raw smoke report](smoke.json) and [loss summary](losses.json) are retained.
Regression loss fell 0.204895640→0.007792971, binary 1.011964679→0.000049709,
and multiclass 1.799789667→0.000078436 after 100 controlled steps.
`make eval-smoke` was attempted afterward but the CLI still has no `eval` command;
its [error](eval-smoke.txt) is retained. The earlier 9,573-test exhaustive pass
predates U5a and is not relabeled as validation of this change.
Actual A100 transport/packing overlap remains a user-run qualification.
