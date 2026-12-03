# Generate datasets while training

`OnlineDatasetStream` uses the same `RunRequest` and generator as the saved-dataset
CLI. It creates tables only as the consumer requests them, with a bounded queue
of prefetched tables. A request for 100 million datasets does not allocate 100
million IDs, tables or checkpoint entries. This is a bounded-memory interface,
not evidence that 100 million datasets are affordable on a particular machine.

Use saved shards when datasets need to be reused independently of the generator.
Use the online stream to begin consuming fresh datasets without preparing the
whole corpus. Both modes retain the same global task IDs and source controls.
The current stream generates on CPU. The training loop may move its tensors to
an accelerator after receiving them.

## Basic consumption

```python
from pathlib import Path
from r0.modules.generation import OnlineDatasetStream, load_request

request = load_request(Path("configs/generation/tabicl-context-mix-cpu.json"))

with OnlineDatasetStream(request, workers=1) as stream:
    for item in stream:
        if not item.training_eligible:
            # Save or inspect item.task before explicitly skipping this candidate.
            inspect_rejected_candidate(item.task)
            stream.acknowledge(item.task_id, used_for_training=False)
            continue
        # Your training function consumes the context/query tensors and updates
        # the model. It is deliberately not implemented by the data generator.
        train_one_dataset(item.task)
        stream.acknowledge(item.task_id)
```

The two callbacks above belong to the consumer. `accepted_by_source` is `True`
for a retained source acceptance decision, `False` for exhausted source retries,
and `None` for a recipe without that acceptance contract. `None` does not mean
accepted or rejected. Source acceptance itself does not prove scientific
usefulness, leakage safety or downstream training quality.

Only one yielded item can await acknowledgement. Calling `next` again before
acknowledging raises an error. `stream.current` retains that item for inspection.
Known exhausted candidates cannot be acknowledged as trained; skipping them is
explicit. State counts acknowledged, trained, source-accepted, source-exhausted
and unassessed items separately. The request count is a number of candidate IDs,
so one million candidates with rejections are not one million accepted datasets.

## Resume with the training checkpoint

Save the exact request, generator revision, dependency versions and stream state
with the model, optimizer and all other trainer state. `state_dict()` contains
only the acknowledged prefix of this rank's task sequence. Prefetched tables and
the currently yielded but unacknowledged table do not advance it.

```python
from dataclasses import asdict
from r0.modules.generation import OnlineDatasetStream, OnlineStreamState

# After successful updates and acknowledgements, put these in ONE trainer checkpoint:
checkpoint = {
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "generator_request": asdict(request),
    "generator_stream": stream.state_dict(),
    # Also retain scheduler/scaler, trainer RNG states and accumulation state
    # required by your training algorithm.
}
save_complete_training_checkpoint(checkpoint)

# Restore the exact request and the model/optimizer from the same checkpoint first.
state = OnlineStreamState.from_dict(checkpoint["generator_stream"])
with OnlineDatasetStream(request, workers=2, state=state) as resumed:
    item = next(resumed)
    # This is the first unacknowledged ID, regenerated with its original identity.
```

Checkpoint publication and persistent storage are the trainer's responsibility.
The save function above must publish a complete checkpoint, rather than separate
model and stream saves. Saving stream progress independently cannot guarantee
correct training resume: it can skip model updates or repeat them. Pinning only
the request is also insufficient for bitwise regeneration if generator code or
numerical dependencies change. No real model-training or Colab reset experiment
is implied by these integration examples.

## Parallelism and limits

`workers` controls CPU generation threads and the maximum number of submitted
tables, including the one awaiting acknowledgement. It defaults to one and is
bounded to 1–32. Results remain in task-ID order regardless of completion order.
Increasing it multiplies simultaneous per-table resource demands; start with one
and measure throughput and memory. This count bound is not an operating-system
memory limit. `RunRequest.max_seconds` and `max_bytes` govern the offline writer;
the online consumer owns its wall-clock and training limits because no archives
are written by this iterator.

For independent training ranks, pass `rank` and `world_size`. Rank `r` receives
`request.start + r + k * world_size`, stopping at the request end. These partitions
are disjoint and exhaustive, including short tails. Every rank must checkpoint
its own acknowledged state at a consistent trainer boundary. The same iterator
is not a concurrent-consumer object: do not copy it into DataLoader workers. If
using external workers, give each its own global rank/partition and consumer
checkpoint. Worker-thread count may change on resume; rank/world-size changes
are rejected because they would change the consumed sequence.

Producer exceptions propagate without advancing the cursor. `stream.failure`
retains the original exception, including any attached failed-candidate evidence.
Close and recreate from the last state to retry that identity. The context manager
cancels queued work and waits for already-running generation to finish; it does
not kill a fitting backend mid-call. Unconsumed prefetched results are discarded
on close and regenerated if needed after resume.

Before a model update, check `item.training_eligible`. It refuses exhausted or
legacy query-selected source candidates; explicit skips remain replayable. This
is a selection boundary, not a usefulness score. Use the context-only policies
in [the quality guide](context-only-source-quality.md).
