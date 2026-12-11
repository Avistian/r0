# A100 production data delivery follow-up

Accepted user direction, 2026-12-11: prepare real training for an A100 80GB-class
GPU, retain all generator families, eliminate expected generation refusals, and
avoid paying for an idle GPU. Use the earlier 256-feature/100-class envelope
(specifications 27/28), extended to 60,000 total rows as requested.

## Required behavior

- Keep explicit, versioned production sampling ranges inside each family's
  supported domain. Retain all families and disclose any changed distribution.
  Expensive reference methods keep their named, smaller shape domains; the
  overall 60K ceiling is not a claim that every Cartesian combination is valid.
- Preserve existing research recipes, raw refusal evidence and resource checks.
  No silent retries, clipping, family replacement or unreported resized tasks.
  Unexpected numerical or resource failures stop qualification with evidence.
- Bind the production manifest, source revision, task identities, shape mix,
  learner identity and resource envelope before preparing data or training.
- Prepare and verify datasets on CPU before GPU allocation when necessary.
  Compare live production, rolling buffered delivery and full upfront preparation
  for the intended finite training segment. Do not materialize 100M datasets by
  default. Preserve task identity, consumption acknowledgement and resume.
- Size startup inventory from conservative measured production/consumption rates,
  planned duration and an explicit stall reserve. Account for per-task bytes,
  batch granularity, host RAM, disk capacity and measured read/decode throughput.
  A finite buffer cannot solve a permanent deficit for an unspecified duration.
- Compare CPU preparation, concurrent producer, GPU allocation, storage and
  transfer costs with caller-supplied prices. Distinguish scenario estimates from
  measured/billed costs. Keep GPU startup/warmup and evidence costs visible.
- Admit the A100 learner path using memory-efficient attention, bounded batches
  and explicit memory reserves. Preserve the small reference/inspection path as
  a correctness oracle. Model support is per adapter/configuration; an A100 label
  alone does not establish that an arbitrary model or batch fits.
- Provide separate CPU preparation and user-started GPU qualification/training
  commands. GPU launch requires verified prepared inventory and matching source,
  workload and model identities. No cloud run is authorized for the agent.
- Verify original refusal cases, fresh identities, boundary shapes, persistent
  delivery/recovery and scalar-versus-scaled learner correctness locally. Retain
  larger hardware-dependent cases as pending until actually executed. Never mark
  the target setup qualified from smoke shapes or byte formulas alone.

## Confirmed starting gaps

The published census used 16×3 catalog shapes and still had 28 ordinary-case
refusals. Reproduction at the same IDs found a width-70 hyperprior draw under a
width-32 cap; an I2 construction estimated at 771,812,912 bytes with only
242,894,804 available; and exhausted retained-record space for parent composition.
The P1 width hyperprior is upper-unbounded: increasing a fixed cap alone cannot
provide zero expected refusals for its entire mathematical support.

Existing 60K evidence is limited to narrow MLP/tree cases. Generic family binding
currently retains its old 20K task carrier. The shared learner has allocation
ceilings of 4,096 context rows, 1,024 queries, 128 features and 32 classes, and
materializes attention matrices. These must not be presented as an A100-ready
60K×256 learner without an explicit scaled execution path and verification.

## Public verification seams

Use the existing public generation, model, training and delivery entrypoints.
Generation tests verify admitted shape/range behavior and replay; learner tests
compare outputs/gradients with the reference; delivery tests verify inventory,
identity, buffering, cost-plan arithmetic and consumption/recovery. Finite tests
do not replace target GPU measurements or establish learning quality.
