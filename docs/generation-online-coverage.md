# Stream a broad coverage plan

`OnlineCoverageStream` generates the same source datasets as an offline
`CoveragePlan`, while interleaving its strata for consumption during training.
It uses the existing exact integer quota allocation, including authored
minimums, weights and hierarchical allocation. A dataset keeps its allocated
global task ID, source seed and stratum request. Changing execution workers or
using the offline writer does not intentionally change its sampled mechanism.

```python
from pathlib import Path
from r0.modules.generation import OnlineCoverageStream, coverage_plan_from_json

plan = coverage_plan_from_json(Path("coverage-plan.json").read_text())
with OnlineCoverageStream(plan, workers=1) as stream:
    for item in stream:
        # item.position is the global mixed ordering position.
        # item.task_id is the original offline source identity.
        # item.stratum identifies the authored coverage stratum.
        if not item.training_eligible:
            inspect_rejected_candidate(item.task)
            stream.acknowledge(item.task_id, used_for_training=False)
            continue
        train_one_dataset(item.task)
        stream.acknowledge(item.task_id)
```

The callbacks are supplied by the consumer. As in the single-request stream,
known exhausted source candidates cannot be acknowledged as trained. A source
acceptance value of `None` means unassessed, not accepted. `plan.total` counts
candidate identities; rejected candidates do not satisfy an accepted-training-
dataset target. The generator does not silently replace them or change quotas.

## Ordering and exact quotas

For a stratum assigned `n` candidates, its local candidate `j` has ordering
priority `(2*j + 1) / (2*n)`. The stream merges those sequences in increasing
priority, breaking exact ties by canonical stratum key. Comparisons use exact
rational arithmetic, not floating-point approximations. Zero-quota strata
produce no candidates. For quotas 4/2/1, the stratum sequence is
`a, b, a, c, a, b, a`, instead of consuming all of `a` before starting `b`.

This is a deterministic r0 scheduling policy for an already authored finite
allocation. It is not an iid categorical draw, a new paper mixture law, or proof
that a finite prefix contains every rare method. Source distributions and global
quotas remain unchanged; only consumption order changes. Minimums and beyond-paper
options remain those of the supplied plan, not a hardcoded TabICL-only mixture.

## Checkpoint semantics

Use `OnlineCoverageState.from_dict(saved_state)` and pass it as `state=` when
reopening a stream with the same plan, rank and world size. Worker-thread count
may change. Save the exact plan and pinned generator/environment versions with
the state. Save model, optimizer, trainer RNGs and all other required trainer
state in the same complete checkpoint, as described in
[the online generation guide](generation-online.md#resume-with-the-training-checkpoint).

```python
from r0.modules.generation import OnlineCoverageState, OnlineCoverageStream

# Save this together with the corresponding complete trainer checkpoint:
saved_state = stream.state_dict()
saved_plan = plan.to_json()

# After restoring the trainer and exact plan:
state = OnlineCoverageState.from_dict(saved_state)
with OnlineCoverageStream(plan, workers=2, state=state) as resumed:
    item = next(resumed)
```

The checkpoint distinguishes two quantities:

- Each stratum's `scheduled` count describes the global mixed prefix through
  this rank's last acknowledged candidate. It includes other ranks' positions.
- `acknowledged`, `trained`, `accepted_by_source`, `exhausted_by_source` and
  `source_acceptance_unassessed` count this rank's acknowledged candidates only.

Prefetched and yielded-but-unacknowledged candidates are absent from both
committed progress measures. An initial zero-acknowledgement checkpoint always
has an empty scheduled prefix, even if generation workers have already prepared
tables. Closing and restoring that checkpoint regenerates those identities.

Restoration checks plan/partition/version identity, exact field schemas, quota
bounds, own-rank counter bounds and totals, and reachability of the canonical
global prefix. Prefix validation compares the latest emitted priority to the
earliest remaining priority across strata, without scanning historical task IDs.
These checks establish structural consistency. The counters are consumer-owned
checkpoint claims, not authenticated evidence that training actually consumed
every table or applied model updates. They do not independently reconstruct the
complete per-rank training history.

## Bounded execution and distributed ranks

The scheduler stores one next priority per nonempty stratum. A bounded prefetch
window retains at most `workers` candidate tickets/results, including the current
unacknowledged item. Each ticket stores a stratum-count prefix snapshot, so
metadata is bounded by strata times workers, rather than the total number of
datasets. A 100M plan does not allocate a 100M-element permutation or ID list.

Rank `r` consumes mixed-order positions `r + k * world_size`. Other ranks'
positions advance only the local scheduler; their tables are not generated.
Each rank checkpoints its own state. Restoring rebuilds the scheduler directly
from the retained prefix, with work proportional to strata rather than previous
candidate count. Each external rank still traverses intervening scheduling
entries, so distributed scheduling work is repeated across ranks. That tradeoff
does not multiply dataset fitting, but its throughput should be measured.

The current implementation generates on CPU with bounded thread prefetch.
Default `workers=1`; higher values multiply concurrent per-table resource demand.
Producer errors propagate without acknowledgement and remain in `stream.failure`;
`failure_task_id` identifies the failed source even after close. `stream.current`
retains a yielded candidate for inspection. Context-manager cleanup cancels
queued work and waits for active backend calls. No scientific filtering benefit,
100M throughput/storage qualification, hosted Colab reset, or actual model-training
acceptance is claimed by the iterator tests.

Before a model update, check `item.training_eligible`. It refuses exhausted or
legacy query-selected source candidates; explicit skips remain replayable. This
is a selection boundary, not a usefulness score. Use the context-only policies
in [the quality guide](context-only-source-quality.md).
