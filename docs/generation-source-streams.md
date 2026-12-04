# Save or stream fresh synthetic datasets

For a runnable mixed-family CPU example and a step-by-step training adapter sketch,
see [diverse datasets and training](diverse-datasets-training.md).

Open [generation-source-streams.ipynb](../notebooks/generation-source-streams.ipynb)
for small CPU examples of both workflows, pinned to source revision
`79715ee3503f664bebf9f1a9532270306fe05b09`. It uses the same dynamic source
request for offline generation and online iteration. The mixed example covers
causal MLP and tree mechanisms with retained whole-table retries; it is not the
complete paper-method portfolio or a production coverage preset.

## In Colab

1. Run the pinned setup in a fresh runtime. It creates a separate Python
   environment using the checkout's lockfile. Data cells run that interpreter.
2. Mount Drive and choose a persistent output directory. Keep the revision,
   request and output path unchanged when resuming. Use one coordinator.
3. Run the four-dataset offline example, then repeat it. The repeated command
   must generate zero new datasets. Inspect the saved source decisions and
   replayed values, not only the process return code.
4. Run the online demonstration. It generates a dataset in memory without
   writing a dataset archive. The demonstration acknowledges an explicit skip;
   it performs no model update.
5. Run the interruption simulation. It yields a dataset without acknowledging
   it, closes the iterator, then reopens from the old checkpoint with a different
   worker count. The same dataset identity must reappear.

The online state advances only on acknowledgement. Prefetched datasets are not
consumed, and closing or losing the runtime can require regenerating them. A
failed producer leaves its identity unresolved; the original exception remains
available. The default is one worker; additional workers bound the number of
in-flight datasets, not process memory in bytes. Each generated dataset still
has its own resource admission limits.

## Connect a training loop

Use `OnlineDatasetStream` with the existing generation request. For each item,
check `item.training_eligible` before a model update, and retain
`accepted_by_source` separately: false denotes a retained exhausted candidate, true
denotes source acceptance, and `None` means that this recipe has no supported
source acceptance contract. Source acceptance is not a guarantee of useful
training signal.

After a successful optimizer update, acknowledge that item as used for training.
Save the stream state together with the model, optimizer, scheduler, scaler and
training RNG states in one consistent training checkpoint. Restoring only the
stream cursor cannot restore a model update. Explicitly skipped candidates
advance the source cursor but do not increase the trained counter. A known
exhausted candidate cannot be acknowledged as trained.

Distributed consumers use fixed rank/world-size partitions. Save each rank's
state and keep that partition fixed when resuming. Changing prefetch worker
count is supported; changing distributed partition geometry requires a separate
repartitioning design. Do not create multiple independent consumers using the
same rank and checkpoint.

## Plan 100M without requiring 100M files

Offline shards are useful for inspection, repeatable comparisons and recovery.
Online generation can supply fresh datasets as training consumes them, avoiding
the need to retain every table simultaneously. This does not remove generation
cost or guarantee the generator can keep a GPU busy.

Use the [broad campaign guide](generation-campaign-guide.md) to choose explicit
family/regime quotas and audit coverage. The focused mixed-source example does
not automatically supply those quotas. Count source identities, accepted
candidates, consumed training datasets and retained artifacts separately.
Measure representative throughput and memory before scaling; the notebook's
100M cell constructs a stream description without iterating it.

Local cell execution checks generation, saved replay, iterator checkpoints and
restart semantics. Hosted setup, Drive durability, a real Colab runtime reset,
GPU training and 100M throughput remain **NOT_RUN** or **NOT_MEASURED**.

For broad mixed online generation, use [the coverage notebook](../notebooks/generation-online-coverage.ipynb) and [its guide](generation-online-colab.md).

The pinned notebook remains a historical source-law/explicit-skip demonstration.
For training on a current checkout, use `configs/generation/tabicl-context-mix-cpu.json`
and the [context-only quality policies](context-only-source-quality.md).
