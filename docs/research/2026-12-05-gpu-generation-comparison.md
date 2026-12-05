# Comparing parallel synthetic generation on CPU and GPU

Subsequent execution is documented in the [completed Modal diagnostic](2026-12-05-modal-generation-profile.md). The pre-run research and estimates below remain separate from those measurements.

Research date: 2026-12-05. Scope: a proposed benchmark protocol, official-source inspection and local source inspection. GPU benchmarking: **NOT_RUN**. The parent session reports local PyTorch `2.15.0+cpu`, `torch.version.cuda=None`, CUDA unavailable, zero devices and no `nvidia-smi`. No GPU throughput, speedup or cost is measured here. No cloud execution, installation or dataset download was performed.

## What should be compared

Compare identical generation proposals across execution strategies, separately for every supported mechanism family and representative shape. Report both completed tasks per second and useful generated rows/cells per second. A device argument, CUDA output tensors, parallel task submission and batched GPU kernels are four different properties; none alone proves end-to-end CUDA generation.

Local source inspected at HEAD `defcee7b5733ec8d20f7076f684b4b77dbe07bb2` (working-tree edits may coexist):

- [RunRequest](../../src/r0/modules/generation/lib/requests.py) accepts `cpu`/`cuda` generally, but explicitly requires CPU for probability forests, observation runs, standalone tree recipes including Mitra, and calibrated/sample-policy GP requests. This is a partial capability inventory, not proof that every remaining path executes on CUDA.
- [Parallel generation](../../src/r0/modules/generation/lib/parallel.py) uses `ThreadPoolExecutor`. Increasing `workers` therefore measures existing thread concurrency; it does not introduce a process pool or vectorized task dimension.
- [Retried TabICL output](../../src/r0/modules/priors/lib/tabicl_retry_output.py) explicitly requires CPU replay. [Converted output](../../src/r0/modules/priors/lib/tabicl_converted_output.py) validates a retained source and constructs output tensors from retained conversion features. Measure construction, validation and transfer separately before attributing CUDA acceleration.
- [Group serialization](../../src/r0/modules/generation/lib/groups.py) calls `detach().cpu().numpy()`. [Worker reporting](../../src/r0/modules/generation/worker.py) times `run_generation` and persistence together; this is a useful broader boundary, not a pure kernel timer.

Assign each case one of: `CPU_ONLY`, `CUDA_REQUEST_ACCEPTED_UNVERIFIED`, `CPU_GENERATION_DEVICE_TRANSFER`, or `CUDA_COMPUTE_VERIFIED`. Only a successful instrumented GPU run can establish the last state. Keep unsupported cases in the inventory rather than silently dropping them from an “all generation” result.

## What upstream establishes

The official TabICL repository states that v2 training generates priors in DataLoader workers, whereas v1 used pregenerated disk datasets. Its prediction-device API concerns inference and does not establish prior-generation acceleration. These are upstream workflow descriptions, not evidence that r0 matches either implementation. [Official README](https://github.com/soda-inria/tabicl#training)

The inspected upstream `MLPSCM` passes its device to the input sampler and moves neural layers to that device; its forward pass evaluates those layers. This identifies a device-aware neural component, not an all-family CUDA guarantee. [Official MLPSCM source](https://raw.githubusercontent.com/soda-inria/tabicl/main/src/tabicl/prior/_mlp_scm.py)

Upstream `SCMPrior` and `GraphPrior` expose `n_jobs`, per-generation thread settings, group/subgroup sizes and device. Their batch paths generate individual datasets via a list or `run_parallel`, then stack or construct nested tensors and move results to the requested device. Thus batch assembly is not necessarily batched mechanism evaluation. Grouping also encodes parameter sharing, so it must not be changed merely to improve timing without checking the recipe semantics. These observations refer to mutable upstream `main` inspected today; pin an upstream commit before a reproducible comparative run. [Official dataset source](https://raw.githubusercontent.com/soda-inria/tabicl/main/src/tabicl/prior/_dataset.py)

## Proposed paired experiment

Freeze a proposal manifest: recipe/version, seed and task ID, mechanism parameters where retainable, shape, dtype, task type, observation/selection policy and retry limit. Preserve failures and rejected proposals in the denominator. Use the same manifest for every variant. Separate tiny, typical and stress shapes within existing admitted resource limits; stratify neural/SCM, GP, tree/forest, observation, calibration and filtering work instead of averaging unrelated costs together.

| Variant | Execution | Purpose |
| --- | --- | --- |
| C1 | CPU, one task worker, fixed intra-op threads | Serial reference |
| CW | CPU, existing workers 2 and 4; separately vary intra-op threads | Current concurrency and oversubscription |
| G1 | CUDA-capable path, one worker, one task at a time | Device benefit without batching |
| GW | Same CUDA path with existing workers 2 and 4 | Host submission concurrency; verify actual streams |
| GB | One GPU owner, compatible task microbatches 2, 4, 8, 16 | True batched numerical execution, if implemented |
| CG | CPU producers plus bounded queue to one GPU consumer | Overlap host work and transfer where supported |

These are proposed configurations, not implemented capabilities or authorized hardware runs. Start at the smallest sizes and stop a sweep at the declared memory/time cap. A `group_size` controlling persistence must not be relabeled as compute microbatch size. For multiprocessing experiments, name the backend and use `spawn` or `forkserver` for CUDA subprocesses; control CPU thread counts to avoid nested oversubscription. [PyTorch multiprocessing guidance](https://docs.pytorch.org/docs/2.15/notes/multiprocessing.html)

For GB, bucket by numerical compatibility: mechanism family, graph topology or neural architecture, row count, feature count, hidden width/depth and dtype. Freeze task identities before bucketing; restore output order afterward. Record queueing time and padding fraction. Padding must be masked in statistics, calibration, target conversion and selection. Do not equate tasks sharing dimensions with tasks sharing sampled mechanisms. Measure the natural variable-shape mixture as well as each bucket; a homogeneous synthetic benchmark can conceal production packing costs.

Proposed repetition policy: one separately recorded cold run; warm up each supported configuration and shape without counting warmup tasks; at least five bounded steady-state repetitions of the same manifest, alternating variant order. Retain every repetition and report median, dispersion and paired speedup ratios on identical completed workloads. Predeclare counts and limits; if too few samples complete, label precision insufficient. For small isolated kernels, `torch.utils.benchmark` supports repeated measurements and amortized timer overhead. [Benchmark utilities](https://docs.pytorch.org/docs/2.15/benchmark_utils.html)

## Timing and profiling boundaries

Instrument recipe sampling/construction, mechanism calibration/fitting, observations/targets, conversion/filter/retry, host-to-device transfer, device compute, device-to-host transfer, validation/trace assembly, compression/write and durability separately. Also measure the complete wall-clock path from proposal submission to the chosen completed-output boundary. Use separate boundaries for GPU-ready training tensors and durable replay bundles; neither substitutes for the other.

CUDA work is asynchronous. For isolated end-to-end CUDA timing, synchronize the device before starting a monotonic wall timer and after all work before stopping it. For device intervals, use CUDA events and wait for completion. With multiple streams, establish dependencies so the measured end event follows every relevant stream, or use whole-device synchronization at the outer boundary. Synchronizing each inner stage changes overlap, so use instrumented diagnostic runs separately from throughput runs. [PyTorch CUDA semantics](https://docs.pytorch.org/docs/2.15/notes/cuda.html)

Capture a short `torch.profiler` trace with CPU and CUDA activities and named stage ranges. Inspect kernels, copies, launch gaps and synchronization; use shapes/memory/stack collection only for diagnostic runs because tracing adds overhead. Do not sum overlapping kernel durations and call the result elapsed time. [Profiler documentation](https://docs.pytorch.org/docs/2.15/profiler.html)

Measure pinning and transfer strategies rather than assuming improvement. Manual pinning can add blocking overhead; asynchronous device-to-host output must be complete before CPU validation or serialization reads it. Record transferred bytes and count copies. [Official transfer tutorial](https://docs.pytorch.org/tutorials/intermediate/pinmem_nonblock.html)

For every run retain hardware/software identity, source revision plus dirty diff identity, request manifest, workers/backend, intra-op/BLAS threads, microbatch/bucket policy, dtype, seed policy, warmup and timing boundaries, elapsed time, attempted/completed/rejected/failed counts, rows/cells, peak host RSS, CUDA allocated/reserved memory, output bytes and trace paths. Report process-wide CUDA memory carefully when threads share an allocator; it is not per-task memory.

## Correctness, numerical agreement and replay

Check schema, shapes, finite values where required, missingness, class vocabulary, context/query indices, task IDs and retry/selection outcomes before accepting speed measurements. Preserve proposal coverage across worker counts and bucket order. A concurrent optimization must not silently change which tasks are retained.

Same seed does not guarantee identical CPU/GPU output or reproducibility across releases. Declare two different checks: exact replay under the recorded implementation/environment, and CPU/GPU numerical or distributional agreement. For numerical comparison, retain shared mechanism parameters and exogenous draws where possible, then compare outputs with justified tolerances. If generation uses different device RNG streams, test distributional properties separately; do not claim paired sample equivalence. Deterministic settings can affect performance and belong in the record. [PyTorch reproducibility guidance](https://docs.pytorch.org/docs/2.15/notes/randomness.html)

If changed arithmetic alters a discrete threshold, label, filter decision or retry sequence, retain that disagreement explicitly even when continuous errors are small. GPU throughput alone does not establish recipe fidelity, useful generator coverage or downstream model quality. Those require separate evidence.

## Authorized Modal qualification: price estimate and precision limits

Update: the user authorized a bounded Modal GPU profiling run after PR publication, and the parent agent reports PR #350 published at `defcee7b`. This research agent has not launched anything. Local CUDA remains unavailable; remote results and settled charges are **PENDING**. The following is an estimate, not a billing receipt or a hard whole-app spend cap.

The live official pricing page opened on 2026-12-05 lists these standard Function rates. Its live T4 rate differs from an older search-result snippet; the opened official page is used here. [Modal pricing](https://modal.com/pricing)

| Resource | USD rate | Quantity | USD/second |
| --- | ---: | ---: | ---: |
| NVIDIA T4 | 0.000150/GPU-second | 1 | 0.00015000 |
| CPU physical core | 0.0000131/core-second | 4 | 0.00005240 |
| Host memory | 0.00000222/GiB-second | 8 | 0.00001776 |
| Combined | | | **0.00022016** |

At these rates, 900 seconds of execution is **$0.198144**. Conservatively charging all resources for another 180 seconds of startup yields **$0.2377728** for 1,080 seconds. Adding the default 60-second billed idle period yields **$0.2509824** for 1,140 seconds. Modal bills application load and idle container time as well as processing; its default idle period is configurable. These figures exclude build, storage, egress, regional/nonstandard pricing and any additional attempts. Credits are not assumed. [Billing FAQ](https://modal.com/pricing)

Resource requests alone are not caps: CPU/memory billing follows the higher of request and usage. Use explicit tuple limits, e.g. `cpu=(4, 4)` and `memory=(8192, 8192)` for four physical cores and 8 GiB; the memory parameter is MiB. CPU is throttled at its limit and exceeding the memory limit kills the container. Avoid increased disk requests that implicitly raise the billable memory request. [Modal resource limits](https://modal.com/docs/guide/resources)

The proposed execution controls are one T4, one submitted input, `max_containers=1`, `retries=0`, `timeout=900`, and `startup_timeout=180`, with an explicit short idle window and application shutdown. Execution timeout excludes scheduling and startup; timeout enforcement can run a few seconds late. Thus 900+180 seconds is a planning envelope, not an exact dollar cutoff. Record actual startup/execution/idle times and provider attempt identities, and do not resubmit an ambiguous invocation merely because local acknowledgement was lost. [Timeout semantics](https://modal.com/docs/guide/timeouts)

**Build cost is separate and NOT_MEASURED.** The function resource/time settings do not establish an image-build budget. Retain build duration, resource configuration and billing evidence separately; add the resulting charge to the runtime charge before reporting aggregate spend. No total build-inclusive cap is established by the arithmetic above.

T4 is a Turing GPU. NVIDIA documents 64 FP32 cores but only two FP64 cores per Turing SM, and describes its double-precision throughput as lower than Volta's. Its Tensor Core marketing throughput must not be used to predict float64 generation speed. [NVIDIA T4 technical brief](https://images.nvidia.com/aem-dam/en-zz/Solutions/design-visualization/solutions/resources/documents1/TechBrief_T4.pdf), [NVIDIA Turing tuning guide](https://docs.nvidia.com/cuda/turing-tuning-guide/index.html#instruction-scheduling)

For r0 paths using float64, preserve the original dtype in the primary paired comparison. A separate float32 experiment must declare changed precision and pass numerical/selection/replay checks; it is not a transparent performance optimization. A slow T4 result establishes behavior on that hardware and workload, not that GPU generation is generally unhelpful.
