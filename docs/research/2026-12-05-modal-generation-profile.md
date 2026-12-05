# CPU/CUDA generation diagnostic on Modal

This report separates dataset breadth from execution speed. See the
[configuration breadth estimate](2026-12-05-dataset-breadth-estimate.md) for what
can be expressed and what remains unknown about useful diversity. Neither CUDA
output placement nor high tasks/second demonstrates rich tasks or transfer benefit.

Final diagnostic: **143/155 CPU passes; 122/155 CUDA passes**, with all refusals
and six CUDA numerical disagreements retained. Two concurrency sweeps show no
consistent broad speedup. CUDA is not qualified as a general replacement; the
tree-graph target discrepancy reaches **0.12227**.

## Workload and interpretation

The first submission uses frozen source `3f5e0eaca2b24dadce30f6bc10ff8137e3161ec9`.
PR #350 was published before this explicitly requested Modal work started.
The tracked source/config/script payload was extracted from Git and SHA256
manifested; credentials, unrelated working files and local archives were excluded.
One T4, four CPU cores, 8 GiB host RAM, one Torch thread, at most one container,
zero function retries and a 900-second function deadline were configured.
The subprocess has an 840-second watchdog and earlier per-case/phase caps.

The planned matrix is 48 catalog assemblies × three task types, plus 11 existing
bare GPU qualification routes: 155 paired requests. Catalog draws use 16 rows,
three features, eight context rows and fixed task-addressed seeds. The bare
reference recipes have their own retained shapes. The schedule records all inputs.
This covers named catalog routes, not every possible mechanism combination,
observation stack, source wrapper or shape. Existing unsupported paths and
resource refusals remain visible. No precision change or silent device fallback
is introduced.

Each route times admission, generation, request validation, archive save and
archive reload separately. CUDA synchronization brackets timings. Both devices
undergo archive round-trip comparison; paired floating tensors use 1e-10 absolute
and relative tolerance, with exact integer/class/schema comparison. Complete
input/target buffer hashes are retained. Regression/reference CPU profiles are
separate repeats, and profile overhead is excluded from unprofiled stage times.
Profile self times may be summed; nested cumulative times must not be summed.

The concurrency sweep uses eight 256×16 regression tasks per setting through
public generation and persistence, with 1, 2 and 4 workers. Sorted complete table
hashes must match the same-device serial run. These workers use a thread pool;
this is not vectorized GPU batching. Operator profiles on 1024-row linear/network
requests separately check actual CUDA activity.

There is one timed observation per case/setting, CPU before CUDA, rather than a
randomized repeated steady-state benchmark. CUDA is initialized before measurement,
but every family/shape is not independently warmed. The host has bounded resources;
brief read-only progress inspections also occurred. Tiny tasks emphasize overhead.
Do not extrapolate these timings to sustained production, other GPU types, large
tables, float32, a training pipeline or 100M-task cost. The
[comparison protocol](2026-12-05-gpu-generation-comparison.md) specifies the stronger
repeated experiment needed for those claims.

## What the first completed partition shows

The first app, `ap-QlLVT9KvSnqTL75ZzHuktp`, stopped after returning its evidence.
The child diagnostic took 768.15 seconds; the enclosing function including evidence
packing took 780.93 seconds. It returned 86,703,722 raw evidence bytes, authenticated
by the SHA256 in its submission receipt. It reached cases 0–84; both devices for
cases 85–154 remain explicitly NOT_RUN_TOTAL_CAP in that original packet.
A separate bounded app covers only those 70 unrun pairs, with unchanged generator
source and request schedule, and repeats the concurrency sweep as a second timing
observation. No failed route is retried and the original skipped states remain.

First-partition route outcomes: CPU 82 PASS / 3 resource errors; CUDA 65 PASS /
12 CPU-only tree refusals / 3 resource errors / 5 numerical-agreement failures.
The five failures are multiclass graph GP, mixed, parent-extension, MITRA2-parent
and TabICLv2-parent cases. Post-hoc inspection of their saved CPU/CUDA archives
found identical target labels but input absolute differences from 1.11e-9 to
1.38e-7. The declared 1e-10 test still fails; label agreement does not erase it or
establish distributional equivalence. CPU profiling has 25 complete captures and
one 30-second timeout (MITRA2-parent regression); its partial raw profile is retained.

The first eight-task, 256×16 persistence sweep measured:

| Family | Workers | CPU seconds | CUDA seconds |
| --- | ---: | ---: | ---: |
| Linear | 1 | 0.1380 | 0.1722 |
| Linear | 2 | 0.1308 | 0.1186 |
| Linear | 4 | 0.1168 | 0.1260 |
| Dense network | 1 | 0.7915 | 0.8282 |
| Dense network | 2 | 0.7879 | 0.8157 |
| Dense network | 4 | 1.0040 | 0.8188 |
| Linear graph | 1 | 18.9376 | 19.3877 |
| Linear graph | 2 | 19.5214 | 19.4179 |
| Linear graph | 4 | 19.5679 | NOT_RUN_TOTAL_CAP |

Every measured setting completed 8/8 and matched its same-device serial table
hashes. These short observations show no broad device speedup, and no graph gain
from extra threads. The occasional faster CUDA/worker setting is not sufficient
for a general acceleration claim. Do not compare these numbers directly to the
older local ARM CPU probe, which used different shapes, hardware and batch sizes.

## Bottlenecks and the next implementation work

For the EM graph regression, cProfile recorded 1,702,212 calls to the recursive
`function_record_cost.visit`, with 4.013 seconds self time, plus 1.029 seconds in
`is_dataclass`. The pipeline graph recorded 4,703,507 visits and 10.266 seconds
visitor self time. The linear graph recorded 1,045,451 visits. These are profiled
call counts/times, not unprofiled throughput. They identify CPU metadata traversal
as a major bottleneck; moving output tensors does not accelerate it.

CUDA operator profiles successfully recorded actual double-precision matrix
multiplication kernels for linear and dense-network evaluation, as well as copies
and validation reductions. Thus numerical CUDA work is present. This does not
establish GPU random sampling or GPU construction of the retained source records.
CPU operator entries and their CUDA kernel entries can account for the same work;
do not sum all displayed device times as independent costs.

The next optimization should first reduce repeated immutable-record walks,
serialization and reconstruction while preserving admission bounds, authentication,
tamper rejection and exact same-device replay. Separate trusted in-process objects
from untrusted deserialization carefully; disabling validation is not an acceptable
benchmark optimization. Profile each resulting change against this fixed packet.

Then implement and qualify true GPU batches for compatible frozen mechanisms and
shapes, with explicit task RNG identities, masked padding, bounded queues and
restored task order. Preserve source-specific sampling and sharing laws; changing
precision or moving RNG algorithms requires separately versioned fidelity evidence.
Measure natural variable-shape mixtures and larger numerical workloads before
choosing a larger GPU. CPU-only tree/fitting paths need their own backend or
producer strategy. A small float64 T4 diagnostic cannot establish that GPUs are
unhelpful generally, or that a float32/A100 implementation will be faithful/faster.

## Combined completed results

The continuation app `ap-cqjfL3NdGpayATLKVVBgaW` used harness revision
`904953b3b46d99771a298959661011a8173a6d74`, adding interval selection without
changing generator/configuration/case source. The complete request schedule was
byte-identical across apps, and every source/config/case file hash matched.
It completed in 334.83 enclosing-function seconds. Both apps are stopped with
zero active tasks; no further compute is running.

All 155 requests were attempted once on each device across the disjoint census
partitions. Original first-partition skipped records remain in the evidence.

| Outcome | CPU | CUDA |
| --- | ---: | ---: |
| Full route/round-trip/agreement PASS | 143 | 122 |
| Explicit CPU-only backend | 0 | 18 |
| Resource refusal | 12 | 9 |
| CPU/CUDA numerical disagreement | n/a | 6 |
| Remaining unrun request/device pairs | 0 | 0 |

All 11 bare reference routes passed on each device. The 59 planned CPU profiles
produced 51 complete captures, one timed-out partial capture, and seven absent
captures because their CPU generation was refused. Counts are outcomes of this
fixed diagnostic manifest, not population acceptance-rate estimates.

**The sixth numerical failure is materially larger than the first five.**
`graph/tree/regression`, case 96, has maximum input difference 0.02182065 and
maximum target/score difference 0.12227072. Saved records differ only in the
execution field; contexts and query indices match. A split-boundary or other
backend numerical issue is a hypothesis, not a diagnosed cause. This needs a
separate minimization/repair; blanket CUDA qualification is HOLD. The published
buffer comparison retains this result, and no tolerance was relaxed.

The second concurrency sweep completed all 18 settings, including the setting
skipped by the first time cap. Across both sweeps, 35 complete eight-task batches
saved 280 tasks; every completed batch matched its same-device serial hashes.
The second observation was:

| Family | Workers | CPU seconds | CUDA seconds |
| --- | ---: | ---: | ---: |
| Linear | 1 | 0.1116 | 0.1089 |
| Linear | 2 | 0.1094 | 0.1262 |
| Linear | 4 | 0.1092 | 0.1130 |
| Dense network | 1 | 0.7447 | 0.7673 |
| Dense network | 2 | 0.7619 | 0.7885 |
| Dense network | 4 | 0.8056 | 0.7963 |
| Linear graph | 1 | 17.5157 | 18.2218 |
| Linear graph | 2 | 18.3074 | 18.5261 |
| Linear graph | 4 | 18.8952 | 18.6599 |

One-worker CUDA/CPU speedup ratios (CPU seconds / CUDA seconds) were
0.80 and 1.03 for linear, 0.96 and 0.97 for dense networks, and 0.98 and 0.96 for
linear graphs. There is no consistent broad gain. Two short observations, and
only one for the final graph/CUDA/four-worker setting, are not confidence intervals.
No vectorized task-batch implementation was benchmarked because none is introduced.

## Evidence and cost

[Compact evidence packet](gpu-profile/README.md) contains original compressed
events/schedules, readable matrix shards, status summaries, top CPU/operator
profiles, environment, buffer comparisons and source/payload/submission receipts.
The complete generated archives and raw CPU profiles remain in the local output
directories named there. These are execution artifacts, not just test assertions.

The two function durations total 1,115.76 seconds. At the researched standard
T4 + four-core + 8-GiB rate of $0.00022016/second, their duration-based execution
estimate is **$0.245645**. This excludes separately billed build/startup/idle and
any other charges. It is not a billing receipt or a whole-app spend cap; actual
billed cost remains **NOT_MEASURED**. Rates and their source links are in the
[pricing/protocol note](2026-12-05-gpu-generation-comparison.md). CPU host peak RSS,
training contention and sustained production capacity were not measured.
