# Per-family CPU bottleneck checks

The user's [second hosted report](hosted-baseline.json) reached 435.88 query
targets/s with two processes against a 3,921.40 resident reference. Forest tasks
accounted for most producer CPU cost. The report alone does not provide the raw
hosted event packet, so no independent hosted raw-event audit is claimed.

## Changes and preserved behavior

- Primitive values and tuples avoid repeated dataclass introspection during
  admission and exact provenance comparison. Limits, type distinctions and
  recursive comparisons remain enforced; no result cache was introduced.
- Continuous tables convert numeric buffers to Python values in bulk during
  episode preparation. Observed finite-value checks and immutable Episode/Row
  validation remain. Mixed categorical/count schemas keep their typed decoders.
- Delivery no longer repeats full request-provenance validation immediately
  after the public producer already performed it. The producer's check remains,
  as do delivery's task-index and training-eligibility checks.

No family, workload stratum, random draw, precision setting or admission cap was
removed. The notebook keeps concurrent production, tensor dataset batching,
thread/process comparisons, three repeats and the existing resource limits.

## Census scope and interpretation

Timings come from a local ARM64 Qualcomm host under WSL2, with 12 visible CPUs
and one numerical-library thread per producer. The exact CPU model is not
reported by `lscpu`; [retained hardware observation](local-hardware.json). This
is a different machine from the hosted GPU report, so absolute times do not
transfer directly.

The schedule covers 48 catalog assemblies × regression/binary/multiclass,
11 reference routes and eight supply strata: 163 cases. Each case requests three
**different task indices**, spaced by 10,000; these are not repeated latency
measurements of one task. Catalog shapes are deliberately small (16 rows,
3 features). The eight supply strata use their existing benchmark shapes.
This does not cover every parameterization, nor establish production readiness.

Both sources complete ordinary measurements for 135 cases; 28 cases retain the
same construction/resource refusals. There are 431 matching completed samples,
including completed samples from partially refused cases. The final instrumented
`graph/mlp/regression` profile times out; its ordinary measurements succeed.

The baseline and optimized source generate exactly matching task and episode
fingerprints for all mutually successful samples. Partial cases retain completed
samples and the first refusal, with later tasks explicitly unrun. Resource
refusals are not performance regressions and their caps were not loosened.

[All-family generation times (CSV)](generation-times.csv) gives a single
spreadsheet with before/after generation time for every case. Generation includes
the producer's required validation. [Detailed part 1](matrix-1.md) and
[part 2](matrix-2.md) also show validation replay, hashing and episode preparation. The
[summary](summary.json) is recomputed by `audit_census.py` from retained per-case
samples and paired delivery blocks. Case receipts retain up to eight largest
self-time and five cumulative-time profile entries, not the complete trace.
Original reports and full pstats remain in the local directories below.

**Stage labels matter:** `generate` in retained receipts means producer generation
**including its required provenance validation**. `validate` is an additional
caller replay used to measure that API's standalone cost. Census totals include
this replay on both sides; they are not optimized delivery latency. Hashing and
episode conversion are separate. The supported census script uses explicit
`producer_including_validation` and `caller_validation_replay` names.

Profiles are separate instrumented calls and never enter stage medians. Summed
profile times are not elapsed workload time. Three-task timing ratios are noisy,
with improvements and regressions retained; they are not significance tests.
Local checks briefly overlapped the original baseline census. The shared host
was not reserved or frequency-controlled, so small changes are inconclusive.

## Actual delivery-path probe

Five blocks alternate old/new process order. Each stratum uses one fixed task,
one unmeasured warmup and five timed samples per process. The old path includes
its caller validation replay; the new path omits it, matching delivery behavior.
Both generate, hash and prepare episodes. Exact task and episode hashes match.
This isolates the CPU path; it excludes queueing, serialization, IPC, trainer
work and GPU execution. It cannot predict concurrent GPU throughput.

`delivery_probe.py` is the formatting-normalized executed program. It uses the
historical digest import because the baseline predates that function's public
export. `delivery-blocks/` retains every sample. Reproduce in alternating order,
with `PYTHONPATH` pointing to each source tree, numerical-library threads set to
one and argument `before` or `after`. Do not run these timings alongside tests.

The final forest delivery median speedup is 1.72×, with block ratios 1.39–1.77×.
Other final medians range from 1.19× to 1.41×, but several blocks regress. The
earlier exploratory missing-data median was 0.94× versus 1.31× in the final
round; this illustrates noise, not evidence that every family got faster.
`exploratory-delivery-blocks/` preserves that earlier round, before the final
typing correction. `delivery-probe-run.json` records source identities and the
alternating order from the operator command; worker receipts themselves do not
independently attest those aspects.

## Remaining costs

| Families | Remaining measured work | Boundary / next step |
| --- | --- | --- |
| Analytic and GP | Kernel/signal evaluation and metadata serialization | Keep the numerical workload; profile realistic large shapes before changing kernels. |
| Causal | Dataclass-to-record conversion and validation | Reuse immutable intermediate representations only with independent provenance equivalence evidence. |
| Fitted trees | Raw function metadata traversal and record conversion | Scalar fast paths help shared checks; forest fitting and complete record admission still cost CPU. |
| Graph and recursive trees | Bounded metadata traversal, string encoding, exact comparisons | Largest residual. Compact typed records are a larger design change requiring exact replay and admission-boundary verification. |
| Networks | Function metadata traversal and dataclass conversion | Same shared costs; construction/resource refusals remain visible. |
| Missing/mixed observations | Observation validation and typed cell conversion | No demonstrated general improvement; do not remove checks or treat missing cells as observed. |
| Pipeline | IPC, parent decoding, feature preparation and training | Re-measure on the target GPU before deciding whether producer-prepared episodes or another transport is worthwhile. |

This change fixes specific measured overhead. It does not claim that every
bottleneck is fixed or that CPU supply now keeps up with the GPU.

## Reproduction and retained source

Baseline: `39ba3d052d3df1a3ee9e6ea75b50aec8a8feec2e`. The final
`runtime.patch` records the runtime diff against that baseline.
`census/metadata.json` records report/schedule hashes and the optimized runtime
fingerprint. The archived original `census_before.py.txt` must be copied to
`scripts/profile_family_supply.py` in a baseline archive so relative workload
imports resolve. It differs from the supported script's improved reporting,
not its task schedule. `census_after.py.txt` is the exact measured optimized
harness, preceding the collector-only empty-profile deadline fix. Its hash is
retained separately from the subsequently fixed supported script. Both use the
same runtime and ordinary measurement procedure. The later script separates profiling failures,
retains task IDs/skips and fingerprints its source.

```sh
# In separate fresh source trees, using the repository's configured environment:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  PYTHONPATH=src /path/to/venv/bin/python scripts/profile_family_supply.py \
  --out /tmp/family-census-fresh --revision ACTUAL_SOURCE_REVISION --seconds 1800

# Recompute the checked-in finite evidence without generating new tasks:
python3 docs/verification/issue33-families/audit_census.py
```

The census has per-sample 30-second, per-profile 40-second and aggregate
1,800-second limits. Request data caps are 8 MiB for catalog/reference cases.
This diagnostic does not have the concurrent benchmark's process-tree RSS
supervisor; do not interpret request byte caps as a hard host-memory limit.

Local raw evidence: `/tmp/r0-family-before`, `/tmp/r0-family-final-census`,
`/tmp/r0-family-final-delivery-blocks`. The earlier exploratory blocks remain at
`/tmp/r0-family-delivery-blocks`. Export receipts using:

```sh
python3 docs/verification/issue33-families/retain_census.py \
  /tmp/r0-family-before /tmp/r0-family-final-census \
  docs/verification/issue33-families/census
```

The user starts the updated pinned Colab notebook. New hosted GPU performance,
GPU occupancy, Drive durability and 100M-task readiness remain unmeasured.

## Review and repository checks

[Independent standards and specification reviews](review.md) have no open
blocking findings. [Check receipts](checks.json) retain the runtime hash and log
hashes. `make check` passed static checks and 4,241 tests, with one skip and six
deselections; the test portion took 449.32 seconds. The following `make smoke` passed in 14.685514
seconds with 211 physical updates, exact recovery and expected failure-fixture
detection. Only its output directory was overridden to preserve earlier packets.

| Controlled task | Training loss before | After 100 updates |
| --- | ---: | ---: |
| Regression | 0.535580 | 0.0186864 |
| Binary | 1.011965 | 0.0000497087 |
| Multiclass | 1.799790 | 0.0000784363 |

Reproduce `make check`, then `make smoke` with a fresh output directory. The
recorded smoke Make override is exactly:

```makefile
smoke: ; $(VERIFY) r0 train --config configs/ci/smoke.toml --out /tmp/r0-family-smoke
```

It was supplied after `Makefile` using `make -f Makefile -f /tmp/r0-family-smoke.mk
smoke`, with `UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv` and
`PYTHONPATH=src`. Logs: `/tmp/r0-family-check.log`, `/tmp/r0-family-smoke.log`.
`make eval-smoke` remains unavailable because the T12 `eval` command has not
landed; no evaluation result is claimed.

The exhaustive suite also passed: **9,338 passed, one skipped**, all 9,339 cases
executed exactly once across eight shards. Longest shard: 1,692.50 seconds.
[Compact receipts and hashes](exhaustive.json); raw receipts and JUnit files are
in `/tmp/r0-family-exhaustive`, with console output at
`/tmp/r0-family-exhaustive-console.log`. Reproduce with a fresh output directory:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv PYTHONPATH=src \
  make test-all TEST_JOBS=8 TEST_OUT=/tmp/r0-family-exhaustive-fresh
```


## Final benchmark packet and notebook

Runtime commit: `9409b434a7cbddf7189dcbc83a93de6155b1268e`. The pinned notebook
uses this exact source. The [final local packet summary](local-summary.json)
records a completed clean-commit CPU run and independent raw-event audit. All
27 attempts completed: two batch pilots, one instrumented diagnostic and 24
comparison repeats. CPU-only verdicts cannot establish GPU capacity. The raw
packet is `/tmp/r0-family-final-packet`.

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/supply_benchmark.py \
  --out /tmp/r0-family-packet-fresh --device cpu --seconds 600 --repetitions 3
python3 scripts/audit_supply_packet.py /tmp/r0-family-packet-fresh
```

This audit checks task identities across workers/repeats, queue bounds, counts,
throughput arithmetic, generation cohorts and pipeline accounting. It does not
certify GPU occupancy. The earlier exploratory packet `/tmp/r0-family-supply`
also passed, but predates the final typing correction and is not the final
source-matched packet.

The notebook has empty outputs, compiles all code cells and regenerates exactly
from `scripts/build_supply_notebook.py`. Use the [run guide](../../sustained-supply.md)
for the user-started GPU run and evidence download. New hosted GPU measurements
remain NOT_RUN.
