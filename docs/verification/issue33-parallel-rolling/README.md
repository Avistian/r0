# Actual rolling producer scaling: local evidence

The single-producer GPU candidate was withdrawn before publication or launch.
It would not establish optimized CPU supply. This implementation adds actual
persistent spawned production to the rolling training path and a separate,
versioned 1/2/4/8/16-worker calibration protocol. It preserves the exact 96-task
bounded manifest; it does not shrink tables or replace failed draws.

## Four-worker finite cohort

`parallel96-summary.json` and its three cohort parts record 96/96 exact identity
and decoded NPZ dtype/shape/byte matches against the serial rolling reference.
`compact96-summary.json` and its three parts independently match the prior
successfully verified compact inventory. Raw report hashes bind the retained
unabridged local evidence. Runtime source SHA-256 and manifest identity are recorded.

`watchdog.json` records a 10 GiB aggregate-RSS / 900-second external local limit.
The run passed, peaked at 5,756,080,128 bytes (5.36 GiB summed process RSS), and
left no live worker/descendant PIDs. Shared pages may be counted in multiple
processes; this is not physical unique memory or an allocation recommendation.
The 123.5-second diagnostic elapsed time overlaps other repository checks and
must not be treated as an isolated speedup benchmark.

The local machine has about 16 GiB RAM and 12 available cores. Sixteen-worker
local execution was NOT_RUN: `tiny16-admission.json` retains the explicit local
safety decision and labels its RSS projection as a projection, not a measurement.
Actual 8/16-worker throughput and A100 execution remain unmeasured.

## Safety and verification scope

Focused tests cover exact serial/process results, out-of-order publication with
ordered consumption, concurrent disk reservations, terminal interrupted draws,
checkpoint reclamation/reopen, abrupt owner/supervisor death and worker cleanup.
Independent static review found two defects that were repaired before acceptance:
a dead supervisor could prevent killing its surviving group, and unexplained
files could escape disk reservation accounting. Original failed checks are retained as `dead-leader-red.txt` and
`orphan-red.txt`; subsequent checks passed.

The scaling runner admits all stages, inventories, memory headroom and derived
configuration hashes before launch. It records matched update/worker time spans
and excludes CPU-prefill monotonic timestamps from the later GPU session. Worker
seconds are summed CPU work, not elapsed production throughput. Results remain
ROLLING_SCALING_ONLY; final steady-state supply and disk recommendations are not
claimed by this local packet.

## Candidate guide

[The launch guide](../../issue33-a100-calibration.md) contains the exact authoring,
freezing, user launch, download and verification commands. `candidate-admission.json`
records offline admission of those authoring commands, the original manifest,
19 GPU cases, complete stage reservations and the list-rate cost scenario. No
provider API or paid run was executed by the agent. Public pricing/resource
pages were read to verify rates and the CPU-only 336 GiB memory ceiling.

The clean serial memory probe (`serial-memory96.json`) passed all 96 tasks and
peaked at 1,912,197,120 bytes (1.78 GiB RSS). Its earlier ad-hoc filename shadowed
Python's `profile` module; `memory-harness-repair.json` preserves that command
failure and the fresh successful rerun. No generator law was changed to obtain
these results. Observed cohort memory is much smaller than the conservative
17 GiB per-producer construction/encoding reservation. This discrepancy must be
kept visible when later right-sizing a production host; the 320 GiB candidate is
not a claim that these 96 tasks empirically require that much memory.

## Final repository checks

`make check` passed: 4,688 passed, one skipped, six deselected (`check.txt`). Static
checks passed. The three warnings are existing NumPy shape-mutation probes and
a scikit-learn class-count fixture. This is local source verification, not hosted
CI acceptance or an A100 measurement.

`make smoke` passed with 211 updates and exact recovery (`smoke.json`). After
100 controlled steps, regression loss changed 0.204896 → 0.007793, binary
1.011965 → 0.000049709 and multiclass 1.799790 → 0.000078436 (`losses.json`).
`make eval-smoke` was attempted and exited 2: the CLI has no `eval` command.
No evaluation table or learning-quality claim is available (`eval-smoke.txt`).

The actual shared CPU Trainer also passed a separate parallel-source integration
(`trainer-parallel.json`, `trainer-tight.json`, `trainer-watchdog.json`). With two
active producers and startup of one dataset, seven more tasks were produced
during training. Task order and final model/optimizer states matched serial
input exactly. Both disk-pressure settings committed durable checkpoints and
reclaimed all acknowledged data, without terminal failures or surviving workers.
This exercises the actual trainer, not just file generation; it is still CPU
integration evidence rather than A100 throughput.
