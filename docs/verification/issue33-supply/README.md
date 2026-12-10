# Sustained supply and dataset batching verification

This follow-up answers whether fresh CPU generation can feed the current GPU
trainer, including true dataset batches. The earlier hosted delivery report used
eight unique datasets and selected queue capacity one. That report established
basic operation, not sustained overlapping supply capacity. Its raw packet was
not independently audited here.

## Implementation and review

The shared learner groups compatible shapes and task types into tensor batches.
Dataset dimensions remain separate through column, row and ICL attention. The
scalar implementation remains a numerical oracle and the inspection path.
Batched output decoding avoids per-dataset GPU synchronization. Shared training
averages dataset losses before one optimizer update.

Independent read-only reviews covered the changes since `7fcd2c06` and subsequent
fixes. The initial spec review retained three findings:

1. Missing reference throughput could raise `TypeError` during final reporting.
2. CPU allocator failures could escape aggregate memory-stop classification.
3. Batch calibration used less than the specified GPU warmup.

All three were fixed and independently re-reviewed. Counterexamples for the first
two failed before their fixes and passed afterward. The standards review found
one heuristic concern: notebook construction depended on text replacements and
cell offsets. Stable IDs, required-cell validation, explicit ordering and a
temporary template resolved it. No remaining actionable findings were reported.
Reviews were static; they do not establish CUDA numerical or performance results.

Other retained checks cover fresh task IDs, bounded queues, warmup exclusion,
resident-reference behavior, dataset-vs-update counts, mismatched generation
identity, inadequate producer coverage, and conservative throughput conclusions.
Regression, binary and multiclass batched predictions and gradients match scalar
reference results on CPU, and changing one dataset does not affect its neighbors.

## Reproduction

Use the configured environment and a fresh output directory:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/supply_benchmark.py \
  --out /tmp/r0-supply-fresh --device cpu --seconds 300 --repetitions 3
python3 scripts/audit_supply_packet.py /tmp/r0-supply-fresh
```

The independent audit reads raw events rather than calling the module's report
builder. It checks comparison membership, generation identity across workers and
repeats, queue/acknowledgement bounds, batch accounting, warmup exclusion, producer
coverage and throughput arithmetic. Calibration and GPU occupancy are outside
that audit's scope. Local raw packets are not available in a fresh clone.

An author-run CPU profiler check used eight compatible regression datasets and
observed 240 `aten::linear` dispatches for scalar forwards versus 30 for a tensor
batch. This confirms tensor batching, not an eightfold GPU speedup. Reproduce in
this environment with the following code (e.g. through `scripts/run_check.py python`):

```python
import torch
from torch.profiler import ProfilerActivity, profile
from r0.modules.model import LearnerConfig, TinyLearner
from r0.modules.priors import LinearRecipe, generate_linear

torch.set_num_threads(1)
model = TinyLearner(LearnerConfig(max_queries=8), rng=torch.Generator().manual_seed(7))
recipe = LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
views = [generate_linear(recipe, seed=i, task_id=i).episode().predictor_view() for i in range(8)]
counts = {}
for name, work in (
    ("scalar_loop", lambda: [model(v) for v in views]),
    ("tensor_batch", lambda: model.forward_batch(views)),
):
    with profile(activities=[ProfilerActivity.CPU]) as trace:
        work()
    counts[name] = sum(e.count for e in trace.key_averages() if e.key == "aten::linear")
assert counts["scalar_loop"] == 8 * counts["tensor_batch"]
print(counts)
```

## Final checks

Final immutable-source CPU packet and repository checks are pending completion.
Hosted CUDA throughput, numerical equivalence on CUDA and hosted Drive copy for
this new experiment remain NOT_RUN. The user starts the pinned notebook on the
target GPU; no cloud execution was initiated by the implementation agent.
