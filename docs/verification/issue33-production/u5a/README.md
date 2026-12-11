# U5a: direct compact input packing

The prepared and rolling training CLI now defaults to direct compact-array input.
It skips scalar `Episode`/`Row` construction and the repeated scalar predictor-view
validation, then packs numeric, categorical, state, kind and context-target tensors.
Public source constructors keep their prior scalar defaults; opt into
`tensor_path=True`. The CLI's `--no-compact-tensor-path` selects the scalar reference.
Already prepared Modal packets keep their frozen source and do not acquire this
change automatically. Finish or inspect the existing attempt first; using U5a
requires a new reviewed packet from the published implementation.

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
| Continuous floats | 76.743 ms | 5.613 ms | 13.7× | 6.038 ms |
| All six feature kinds with missing values | 105.949 ms | 12.366 ms | 8.6× | 12.881 ms |

Every direct observation was faster than every scalar observation. All five tensor
byte hashes and complete preprocessing records match exactly in all 84 timed
trials. The standalone public `read_packed` also matched the scalar reference.
Raw [continuous](continuous.json) and [mixed](mixed.json) records retain read,
view, pack and checksum timings separately. This standalone checksum measurement
does not include the source's entire queue/journal/receipt overhead.

**The 5 ms median acceptance target is not met on this host.** Continuous direct
observations ranged 4.557–9.973 ms; mixed observations ranged 11.831–14.252 ms.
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
at base `cecb4fc4`, including the exact runtime `src/**/*.py` implementation digest:
`775d01212bd11cd72dab96f8ad883c1131d45ad34e30a6f471d7493d99cc99cb`.
The implementation was unchanged across measurement. Subsequent documentation
changes do not change that digest. The exact executed driver is retained as
[executed-benchmark.py.txt](executed-benchmark.py.txt), identical to the repository
script at measurement. The final source factors rolling admission checks into
`rolling_limits.py` to meet the repository's per-file size limit without changing
guard order or behavior. Its rolling/compact/recovery checks passed before this
rerun. The earlier 5.831/15.150 ms run and its original source/check evidence are
preserved separately in [before-helper/](before-helper/README.md); the two timing
runs are not pooled or presented as a paired comparison with each other.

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

`make check` passed on the final U5a implementation at base `cecb4fc4`: **4,597 passed,
1 skipped, 6 deselected**. Static checks passed. The two intentional NumPy
header-mutation warnings and existing sklearn warning are retained in the
[full check log](check.txt). This includes all **32 Modal boundary tests** after
integrating source-archive fix `cecb4fc4`. The earlier standalone
[combined integration output](modal-integration.txt) predates the helper split.

`make smoke` then passed on that combined source: **211 updates**, exact recovery,
11.281899 charged seconds and 544,153,600 peak process-tree bytes. The
[raw smoke report](smoke.json) and [loss summary](losses.json) are retained.
Regression loss fell 0.204895640→0.007792971, binary 1.011964679→0.000049709,
and multiclass 1.799789667→0.000078436 after 100 controlled steps.
`make eval-smoke` was attempted afterward but the CLI still has no `eval` command;
its [error](eval-smoke.txt) is retained. The earlier 9,573-test exhaustive pass
predates U5a and is not relabeled as validation of this change.
Actual A100 transport/packing overlap remains a user-run qualification.

[Validation identity](validation.json) confirms the implementation fingerprint
was unchanged after the ordered checks. GitHub CI run `48831742656` separately
reported storage-measurement and motif-metadata failures; these are being fixed
independently and are not represented as a passing hosted CI run here.
