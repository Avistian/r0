# Issue 33: synthetic task delivery comparison

Status: approved specification; user confirmed the completed design on 2026-12-10.
Ticket: https://github.com/Avistian/r0/issues/33
Design interview: 2026-12-10.

## Purpose and scope

Compare on-demand CPU generation, precomputed task archives and lazy caching
while a fixed learner trains on a single GPU. Produce recommendations for the
measured operating conditions, not an automatic change to the training default.
These are engineering measurements; issue 36 owns downstream-benefit evidence.

The future target is 100 million distinct generated prediction problems, each
with context and query rows. Streaming with bounded prefetch is the candidate
production approach: full-corpus materialization is not required. Saved files
and caching remain bounded experimental comparisons. Distinguish distinct tasks,
task exposures, rows and supervised query targets throughout the report.

The intended pipeline is CPU generation, a bounded prefetch queue, then GPU
training. Measure whether generation keeps the GPU supplied; do not assume it.
Future production work should maximize useful throughput on its actual target
GPU. This experiment's hardware and memory limits are not permanent production
sizing choices, and its findings establish no 100M-task readiness claim.

## Environment and aggregate limits

Main measurements run in a user-started, single-GPU Colab allocation. Local CPU
runs check correctness and measurement machinery using the tiny learner.
Record actual hardware and software identities; comparisons use the same
allocation and conclusions apply only to hardware actually measured.

Initial Colab experiment limits:

- 60 minutes aggregate execution, including pilot, tuning, generation, cache
  construction, training, recovery and failed attempts.
- 8 GiB host memory.
- GPU allocation limited to 75% of device memory.
- 5 GiB task storage.

Stop at the first limit and identify unfinished measurements. Allocate up to
10 minutes to pilot/tuning, 40 to comparisons and 10 to recovery checks.
Hosted execution remains user-started; this specification does not authorize
agent cloud execution.

Use Colab local storage for experimental files and caches. Retain checkpoints
and evidence durably for recovery. Record durable upload/download separately
and include these costs in cross-session reuse and recovery recommendations.

## Fixed learner and workload

Use the existing larger Colab learner preset, frozen across modes. Its capacity
is 128 context rows, 32 query rows and 32 features, with width 32, sixteen
inducing states, four attention heads and two blocks per stage. Record the
resolved configuration and source revision in the experiment packet.

Use representative strata covering smooth regression, forest tasks, binary and
multiclass tasks, a slower GP case, and categorical/missing-value variants.
Include small and larger tables within the learner's capacity. These strata do
not claim qualification of every generator combination.

A bounded pilot determines the task count. Freeze the manifest before comparing
modes, including task identities, recipes, shapes, context/query partitions,
learner configuration, initialization and update schedule. Retain failed
attempts, resource refusals and slow tails rather than silently excluding them.

For delivery-mode isolation, every mode receives the same immutable task
sequence, batch composition and update schedule. Reconcile proposed, accepted,
queued and actually consumed identities, including skipped and reused tasks and
duplicate exposure after restart. Worker count and cache mode must not silently
change the intended prior. If native on-demand execution changes ordering,
measure that throughput separately and label the difference.

## Delivery strategies and formats

1. On-demand CPU generation with bounded prefetch.
2. Precomputed task archives, including their construction cost.
3. Lazy caching: generate a scheduled task on first request, save it, and return
   that exact task on subsequent requests for the same identity. Never
   substitute a convenient cached task for a newly requested identity.

Compare the existing task archive with compression disabled against existing
level-1 compression, preserving identical task contents and integrity checks.
Include all serialization and compression work, including any preflight work,
in measured costs. Defer Arrow/Parquet unless these formats expose a concrete
limitation that warrants revisiting the design.

When cache allowance is exhausted, evict the least recently requested task.
A later request regenerates the exact evicted task and counts that cost.
Oversized tasks pass through uncached, with the refusal recorded.

Measure one pass through distinct tasks and cumulative costs at two and four
passes over the same tasks. Include a cache that fits the working set and one
that deliberately does not, within the overall storage limit. Record actual
working-set sizes and cache allowances in the frozen experiment packet.
Repeated passes measure delivery economics, not downstream learning benefit.

## CPU delivery tuning

Try 1, 2 and 4 CPU generation workers and prefetch capacities of 1, 4 and
16 tasks where resources permit. Enforce memory limits in addition to task-count
limits and record unsupported configurations. Tuning counts against the pilot
budget. Freeze learner and task sequence while tuning, and choose settings by
completed training throughput, including GPU time waiting for data.

Keep the controlled delivery comparison distinct from tuned/native throughput.
Report chosen settings and the cost of discovering them. Retune on the actual
production GPU later; do not extrapolate Colab tuning as universal.

## Measurement and cost accounting

Retain raw event timelines, task-ID traces and timings for generation,
serialization, I/O wait, startup, storage, memory and complete training steps.
Report end-to-end examples per second, consumed query targets per
allocation-minute, generation wait and GPU data-wait time, with separate CPU,
learner-device, wall-time, memory, I/O and storage measurements.

Supply issues 36 and 37 with separate matched-workload and matched-total-cost
results. Equal-budget comparisons primarily use elapsed time on the same Colab
allocation. Do not equate task counts when rows, features, query labels,
batching or attention work differ. Record shape/context distributions and
supervised query-target counts so a reviewer can reconstruct the comparison.

State measurement boundaries, startup/cache construction costs and reuse
amortization assumptions. Count rejected and failed attempts; accepted-only
throughput is not total generation cost. CPU and GPU seconds remain separate
unless an explicit cost model defines their conversion. Monetary comparisons
require an explicit price model.

Retain cold and warm runs with their cache state described. Aim for three
measurements per compared condition, rotating execution order. Prioritize
correctness and repeated measurements over workload expansion. Incomplete or
noisy comparisons do not support declaring a winner.

## Recovery and integrity acceptance

Compare uninterrupted training with restarted training, including a change in
worker count and queued-but-unconsumed tasks. Check shard hashes and require
exact task identities, contents and consumption order. Account for physical
work repeated after rollback and duplicate training exposure explicitly.

Model/optimizer state and consumed-source position must recover together.
Use existing numerical recovery tolerances for learned tensors and predictions:
rtol=1e-5 and atol=1e-6; report observed differences. Task identity and integrity
checks are exact and are not relaxed by these numerical tolerances.

Verify that corrupt and incomplete archives are detected rather than silently
consumed. Retain failure evidence and recovery traces for inspection.

## Reviewable deliverables and completion

Retain the frozen experiment packet, raw timings/timelines, task traces,
integrity receipts and a report. A reviewer must be able to:

- Reconcile proposals, accepted tasks, queued tasks and consumed targets from
  events, including failed attempts and restart/reuse accounting.
- Compare pre/post-restart traces and verify changed-worker recovery and archive
  integrity independently of a test-suite pass.
- Reproduce arithmetic from recorded events to per-consumed-target cost.
- Inspect throughput, resource use and GPU starvation by representative stratum,
  including slow tails and refusals.
- Compare matched-workload and equal-budget results, with cold/warm states and
  repeated measurements visible.
- Determine where streaming, saved files or caching pays off, including initial
  generation and replay costs, reuse count, storage constraints and recovery.

Mark unsupported regimes, uncertainty and incomplete measurements explicitly.
Separate measured results from any 100M-task projection and state projection
assumptions. Hitting a budget cap does not turn missing evidence into a pass.

## Specification handoff

The design frontier is exhausted and the user confirmed shared understanding
on 2026-12-10. This document is the authoritative accepted scope for issue 33.
Implementation was authorized by the user with `$implement 33`. The accepted
scope above is unchanged; implementation and verification are recorded in
[the delivery guide](../task-delivery.md).

Publication and the issue's Approved specification link remain pending. Once
an authorized publication contains the accepted specification, add a
commit-pinned link identifying this document as the authoritative accepted
scope, preserve the rest of the issue, and verify both the linked revision and
issue body. Do not publish a branch solely to manufacture that link.

## Sustained supply follow-up (2026-12-10)

The first hosted report completed, but selected queue capacity one and only eight
unique tasks. The user asked to actually establish whether CPU generation can
feed GPU training. Add a separate capacity experiment, preserving the original
matched delivery comparison:

- Use the existing shared trainer and eight-stratum shapes; isolate setup and
  warmup from steady throughput while charging all work to the original caps.
- Resident CPU task pool supplies the data-ready reference, including the same
  host-to-device/trainer path. It repeats prepared content; streamed tasks use
  fresh deterministic indices with the same cyclic shape/task-type mix. This is
  a throughput reference, not a learning-quality or matched-content comparison.
- Every GPU case warms up for at least 10 seconds and a complete stratum cycle;
  then measures at least 60 seconds, 256 updates and complete cycles.
- Keep a serial queue-one control plus queues 4/16 with 1/2/4 CPU generation
  threads where the CPU affinity allows. Do not select a setting from a short
  pilot. Three rotated repeats retain every result and failure.
- Report completed query targets/sec, data-wait fraction, bounded inflight count,
  distinct fresh task identities and measured generation/training wall overlap.
  Temporal overlap is not CUDA kernel occupancy. The reference itself includes
  current trainer overhead, so it is not the hardware's maximum GPU throughput.
- Conservative descriptive keeps-up rule: min(stream rate)/max(reference rate)
  at least 0.95 and every data-wait fraction at most 0.05, with observed overlap
  and three qualifying repeats. Supply-limited requires even the optimistic
  ratio below 0.95 and every wait fraction above 0.05. Otherwise inconclusive.
- Retain the 60-minute, 8-GiB host, 75%-GPU-allocator and 5-GiB disk caps. Reserve
  10% of the aggregate allowance for copying evidence; stop the campaign on
  memory/storage exhaustion. CPU walkthroughs cannot issue GPU conclusions.
- Provide a pinned user-started Colab notebook, explicit audit output, download
  cell, raw timelines and independent arithmetic/identity audit. Hosted execution
  remains user-started. 100M-task readiness and GPU saturation remain unmeasured.

The user additionally requested dataset batches to improve GPU utilization:

- Implement true tensor batching across compatible dataset shapes/task types in
  the learner, preserving per-dataset attention isolation, predictions and
  gradients against the scalar reference. The shared trainer averages dataset
  losses in one optimizer update; it must not just loop over model forwards.
- Before sustained comparisons, calibrate resident-data batches 1/8/32/128/256
  (CPU walkthrough: 1/4), stopping/skipping on budget or conservative memory
  projections. Select the highest measured query-target throughput among completed
  candidates and freeze that dataset batch size for all sustained conditions.
  This is the best measured bounded candidate, not a global utilization optimum.
- Queue capacity now counts dataset batches, including the current batch. Retain
  raw dataset-level queue, generation, delivery and acknowledgement events.
- The sustained gate is at least 60 seconds, 8 optimizer updates and 256 datasets
  per repeat, rather than 256 single-dataset updates. Preserve complete stratum
  cycles. The resident pool is balanced and at least one full dataset batch.
- Keep-up additionally requires measured-window CPU production to cover at least
  95% of consumed query targets, preventing a prefilled queue from hiding a
  sustained production deficit. Dataset counts and optimizer updates are separate.


## Generator bottleneck follow-up (2026-12-10)

The user supplied a completed CUDA report: resident median 4,051.99 query
targets/s versus roughly 350–400 for streaming, at 256 datasets per update.
Two threads were slower than one, and queues 4/16 differed little. The user
approved profiling and a process-worker comparison, with a new benchmark ready
for their later run:

- Preserve the eight-stratum generator diversity and matched batch calibration.
- Measure per-stratum generator costs and distinguish generation, validation,
  hashing, serialization, parent retrieval/decoding and episode preparation.
- Compare spawned process workers with threads at the same queue-four depth and
  1/2/4 workers where CPU affinity and host memory allow. Retain the serial
  control and resident reference. Remove redundant queue-sixteen conditions from
  this follow-up matrix to stay within the existing allocation allowance.
- Preserve task identities/content, bounded queues, three sustained repeats and
  resource caps. Include all child processes in supervision. Count process
  production when results reach the parent, not while still in transit.
- Capture a separate short Python/operator diagnostic sample for preprocessing
  and tensor-copy analysis. Its overhead must never qualify as throughput
  evidence or enter batch calibration; charge its full cost to the allowance.
- Publish the notebook, updated guide and verification. GPU performance and
  whether processes help remain unmeasured until the user runs it. No cloud run
  is authorized for the implementation agent.

## Per-family bottleneck follow-up (2026-12-11)

The next user-run CUDA report remained supply limited: 3,921.40 query targets/s
resident versus 435.88 for two process workers. The user requested checking each
family and fixing bottlenecks where possible.

- Run a bounded local CPU census of every catalog assembly with regression,
  binary and multiclass tasks, the existing reference routes and eight supply
  strata. Retain the exact schedule, task indices, successful outputs, refusals
  and timing failures. This finite census does not cover every parameterization.
- Report producer generation including required provenance validation, a separate
  validation replay, hashing and episode conversion. Take instrumented profiles
  separately from uninstrumented stage measurements; do not describe the replay
  as part of optimized delivery after that duplicate call is removed.
- Optimize measured shared costs without dropping families, changing random
  draws, reducing diversity, weakening resource admission or bypassing producer
  provenance validation. Removing a redundant caller check is allowed where the
  public producer already guarantees that check.
- Compare exact task and episode fingerprints before and after. Keep resource
  refusals visible and distinguish remaining costs and noisy timing regressions
  from demonstrated improvements. Do not promise every bottleneck is removable.
- Retain reproducible local evidence and publish an updated pinned Colab
  benchmark for the user to test concurrent CPU production and GPU training.
  Local CPU improvements do not establish GPU supply capacity or 100M-task
  readiness. No cloud execution is authorized for the implementation agent.
