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

## Final CPU packet

Author-run packet: `/tmp/r0-supply-final-v2`, source
`31829d9ddbb96a5abeb6c5b57bfc7d323b2e69bd`. The source patch is empty; recorded
dirty state contains only the generated notebook. The command above was run with
that output path. It completed two calibration attempts and 24 comparisons in
256.244964 seconds, selecting four datasets per optimizer update. All GPU verdicts
remain `CPU_ONLY`. [Summary and report hash](summary.json).

The author audit reconciled 17,856 measured query targets and 88 consumed
generation indices. A separate reviewer independently checked raw records,
including 132 generated indices (also covering speculative production), dataset
and update counts, wait fractions, throughput and production coverage. All serial
controls had zero overlap; every larger-queue condition had positive overlap.
The reviewer ran no training or repository tests.

The local copy `/tmp/r0-supply-final-v2-copy` passed copy/readback: 267 files,
3,888,766 bytes, with all receipt hashes independently checked. Supervised copy
cost was 6.045336 seconds, making cumulative custody 262.290300 / 300 seconds.
This is local filesystem evidence, not hosted Drive durability. Reproduce with:

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/delivery_transfer.py \
  --source /tmp/r0-supply-fresh --destination /tmp/r0-supply-fresh-copy
python3 scripts/audit_supply_packet.py /tmp/r0-supply-fresh-copy
```

The reviewer's independent selected-case calculation:

```python
import json
from pathlib import Path

p = Path("/tmp/r0-supply-final-v2")
r = json.loads((p / "report.json").read_text())
for attempt in r["attempts"]:
    if attempt["phase"] != "comparison" or attempt["repeat"] != 0:
        continue
    events = [
        json.loads(s)
        for s in (p / attempt["path"] / "supply-events.jsonl").read_text().splitlines()
    ]
    start = next(e["started"] for e in events if e["event"] == "measurement_started")
    end = next(e["finished"] for e in events if e["event"] == "measurement_finished")
    updates = [e for e in events if e["event"] == "supply_update" and e["phase"] == "measure"]
    targets = sum(e["targets"] for e in updates)
    produced = sum(
        e["targets"] for e in events if e["event"] == "generated" and start <= e["finished"] <= end
    )
    print(
        attempt["condition"], len(updates), end - start, targets / (end - start), produced / targets
    )
```

## Final repository checks

Exhaustive `make test-all TEST_JOBS=8` passed: 9,332 passed and one skipped, with
all 9,333 cases verified exactly once. The longest shard took 1,740.75 seconds.
[Compact receipts and hashes](exhaustive.json). The final quiet `make check`
passed: 4,235 passed, one skipped and six deselected in 440.33 seconds, after
all static checks passed. The first corrected fast run had
4,234 passes and one failure: the existing CPU-v2 CLI verification returned
`INCOMPLETE` before its budget ledger existed. The supervisor killed that worker
after 14.581 seconds; no model training result was produced. Its unchanged test
passed in an isolated rerun and in exhaustive shard 7 (211 expected updates).
[Retained failure receipt](startup-failure.json). The unchanged test also passed
in the quiet final fast run; no CLI watchdog or safety limit was weakened.

The subsequent `make smoke` passed with a fresh output directory
`/tmp/r0-supply-smoke-final`: 211 physical updates, 14.674958 seconds, exact
checkpoint recovery and expected failure-fixture detection. Controlled training
losses before and after 100 updates were:

| Task | Before | After |
| --- | ---: | ---: |
| Regression | 0.535580 | 0.0186864 |
| Binary | 1.011965 | 0.0000497087 |
| Multiclass | 1.799790 | 0.0000784363 |

The smoke recipe used only an output-path override to preserve existing results.
Logs are `/tmp/r0-supply-check-quiet.log` and
`/tmp/r0-supply-smoke-final.log`. `make eval-smoke` remains unavailable: T12's
`eval` CLI command is absent at this revision, so no evaluation result is claimed.

Focused reproduction command:

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py pytest \
  tests/cli/test_train_v2.py::test_v2_document_runs_shared_cpu_verification \
  --basetemp=/tmp/r0-supply-cli-recheck-fresh -q
```

An earlier fast check was intentionally
interrupted after a blank argument-file line expanded discovery; the redundant
entry and blank line were removed before restarting the final check. That
interrupted invocation is not counted as a pass.
Hosted CUDA throughput, numerical equivalence on CUDA and hosted Drive copy for
this new experiment remain NOT_RUN. The user starts the pinned notebook on the
target GPU; no cloud execution was initiated by the implementation agent.
