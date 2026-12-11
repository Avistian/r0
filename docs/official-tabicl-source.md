# Optional official TabICLv2 source

Accepted scope: a persistent, isolated CPU generator using the unmodified public
`PriorDataset` at commit `5cbfd7911897f727e858bafab0ebc4eca513a97c`, plus a bounded
prefetch source implementing the existing shared trainer's TaskSource contract.
No package installation, downloads, vendoring, model execution, or GPU allocation
is performed by this interface. The optional source supplements r0 generators.
It uses the [official BSD-3-Clause source](https://github.com/soda-inria/tabicl/tree/5cbfd7911897f727e858bafab0ebc4eca513a97c)
externally; no upstream implementation is vendored into r0.

Public seams under test are `generation.TabICLv2Config`,
`generation.TabICLv2Generator`, existing `save_group`/`load_group`, and
`training.TabICLv2TaskSource` consumed by `run_training`. External process/API
fixtures keep normal tests independent of upstream packages. Optional local
native verification uses an existing clean checkout and environment.

The child resets its own Python/NumPy/Torch streams per stable task ID. A single
owned process amortizes imports across datasets. JSON control and bounded NPZ
transport never unpickle data. Source revision, dependency environment, settings,
seed, task ID, native-array and canonical-array hashes identify each output.
Generation deadlines, observed RSS, transport size, and queued-memory estimates
are explicit limits. Errors keep their task identity; no skipped-task fallback.
`generator.last_failure` retains the latest failed task ID, source/configuration
identity, bounded error text and attempt elapsed time. Archive it after each
failure if retaining a multi-attempt log; the adapter keeps only this bounded
latest receipt. Batch errors identify the actual failing task, not just the
batch start. Repeated source fetches rethrow a terminal error until explicit
restore, without skipping the failed batch.

Task IDs derive a full SHA-256 receipt, with domain-separated seeds for Python
(256 bits), NumPy (eight 32-bit words), and Torch (64 bits). The parent verifies
the child's exact receipt. The source does not collapse all RNGs onto a shared
32-bit task seed, which would cause many seed collisions in a 100M-task run.

Processed features are continuous, with canonical float64 values preserving the
upstream float32 values exactly. Native classification can choose different class
counts per dataset; the returned vocabulary and split coverage are validated.
Latent scores are unavailable: `(rows, 0)` scores and `probabilities=None` carry
that fact explicitly, without invented oracle targets.

The training source owns one pending batch and bounded ready batches. Calling
`next_batch` again returns the pending batch. Only `acknowledge`, after a successful
optimizer step, advances the durable cursor. Checkpoint restore verifies source,
environment and configuration identity, then regenerates unacknowledged tasks.
The adapter consumes the generator through a public protocol to preserve the
existing dependency direction: training does not import generation.

This slice includes finite saved-group export and local shared-trainer smoke.
Production prepared-manifest/rolling-buffer integration, multiworker tuning,
A100 utilization and disk-reservoir qualification remain separate measurements.

## Use an existing optional installation

The host currently needs Linux with `/proc`, the normal r0 environment, a clean
official `soda-inria/tabicl` checkout at the pinned revision, and that checkout's
declared dependencies already available. Importing r0 does not import TabICL.
The generator starts its child explicitly and reports missing dependencies or a
dirty/wrong checkout as errors. It never downloads or installs them. Set
`dependency_paths` only when intentionally exposing existing package directories
to the child; these paths and imported module paths become part of its identity.

```python
from pathlib import Path
from r0.modules import generation as g, training as t
from r0.modules.model import LearnerConfig

config = g.TabICLv2Config(
    checkout=Path("/path/to/clean/tabicl"),
    rows=1024,
    features=64,
    context_rows=512,
    task="regression",
    count=256,
    seed=173,
    rss_bytes=4 * 1024**3,
    task_seconds=120,
)

# Finite export for inspection or later consumption with g.load_group.
with g.TabICLv2Generator(config) as generator:
    g.save_group(
        Path("official-tasks.zip"),
        ((index, generator.generate(index)) for index in range(config.count)),
        max_bytes=1024**3,
    )
    print(generator.metrics)

# Or generate fresh batches while the existing shared trainer works.
with t.TabICLv2TaskSource(
    g.TabICLv2Generator(config),
    batch_size=8,
    prefetch_batches=2,
    max_buffer_bytes=1024**3,
) as source:
    report = t.run_training(
        t.TrainingConfig(
            max_steps=4,
            tracking="disabled",
            model=LearnerConfig(
                max_context=512,
                max_queries=512,
                max_features=64,
            ),
        ),
        Path("official-training-smoke"),
        source=source,
    )
    print(report)
```

For native variable classification set `task="classification"` and
`max_classes=10`. This is a maximum; the actual class count is recorded per task.
The interface validates that every emitted class appears in both context and
query. Upstream graph and empirical dataset filters, retries and postprocessing
remain enabled. Constant-feature removal can reduce active width; padded output
retains the requested width and records the actual active count.

The split uses upstream's integer range `[context_rows, context_rows + 1)`, and
the returned split must equal the configured integer exactly. No floating split
fraction or silent row/feature reduction is introduced by this adapter.

Always close the source or use its context manager. It owns its generator and
terminates the entire child process group on close, timeout or task failure.
RSS supervision polls the child process tree, so short peaks may occur between
polls. Transport checks cover file bytes and NPZ uncompressed member bytes before
array loading. Queue admission uses a conservative estimate including tensors,
episode objects and temporary copies; it is not an operating-system memory cap
on the trainer. Larger batches/shapes require an explicitly sufficient budget.

Checkpoint restore requires the same adapter settings, checkout/environment
identity and batch settings. It regenerates any unacknowledged tasks from stable
task IDs; prefetch is disposable and never advances the durable cursor. The
receipt binds the native hashes and canonical hashes; timing and process IDs do
not affect task identity. Zero-width scores are intentional and saved-group
roundtrips preserve them. Consumers requiring latent truth must treat that
oracle as unavailable.

One worker supplies multiple datasets per optimizer batch. Setup/import time is
amortized across requests and recorded separately from native generation and
adapter overhead. Native timing includes upstream retries and filters; whole
task wall time also includes source checks, serialization, IPC and validation.
These counters describe the local source, not GPU busy time or a measured disk
reservoir requirement. The example runs the existing small CPU trainer; target
A100 measurements and real-model qualification remain outstanding.
