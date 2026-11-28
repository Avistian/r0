# Fit on discarded rows, then generate a fresh dataset

Set `ensure_iid: true` in the construction controls for `actual-batch-graph` or
`actual-typed-batch-graph` to use the source warm-up lifecycle: execute one full
population to fit the graph, discard its observed rows, then emit a second pass
of the same size. The second pass resamples roots and transform-time parameters
while retaining fitted descendant functions and converters.

```sh
r0 generate --config configs/generation/warmup-batch-graph-cpu.json --out warmup-numerical
r0 generate --config configs/generation/warmup-typed-batch-graph-cpu.json --out warmup-typed
```

Each example generates two independent source graphs, with one emitted dataset
per graph and one dataset per archive group. The warm-up rows are retained only
as fit/replay evidence, not added to training context/query rows or dataset counts.
Omitting `ensure_iid` or setting it to false preserves first-pass generation.
The field must be a JSON boolean; it does not accept string or integer aliases.

Repeat the same command and output directory after interruption. Completed groups
are verified and skipped. Unfinished groups are regenerated from their task IDs,
including the warm-up and emitted pass. Keep the request and output on persistent
storage for Colab. Iterate `data-*.json` completion receipts and load their `.zip`
files with `generation.load_group`; unreceipted interrupted ZIPs are not datasets.

For an already retained first pass, the equivalent Python recipe is:

```python
from r0.modules import priors

continuation = priors.continue_batch_graph(result)
recipe = priors.WarmupBatchRecipe(continuation, seed=31, task_id=9)
task = priors.generate_task(recipe, seed=31, task_id=9)
assert priors.validate_warmup_batch_task(task) == recipe
```

Here `result` is the numerical or typed first pass from its respective guide.
The recipe accepts exactly one later pass with the same row count as the first
fit. Retained recipes require their original seed/task ID, CPU and `count=1`.
Independent campaigns construct a fresh first graph for each task ID.

A warmed dataset shares `source_task_id` with its corresponding first-pass dataset
and has a distinct `episode_id`. Switching between those two outputs therefore
cannot manufacture independent sources for the 100M target. Typed outputs retain
the emitted native category labels, vocabularies, scores and probabilities;
numerical outputs use the shared target adapter. Semantic producer admission
replays the complete lifecycle before accepting an archive completion receipt.
Headless inspection shows emitted rows and records that one warm-up was discarded.

`ensure_iid` is the upstream option name and lifecycle reference, not a claim that
all unconditional dependence disappears. Shared graph parameters and dataset-level
preferences remain shared. This implementation also uses explicit r0 random
streams and adapters, so it does not claim bitwise upstream reproduction. Warm-up
adds generation and replay work; the examples are functional checks, not 100M
coverage, throughput or storage qualification. Arbitrary later-pass histories are
available through the graph continuation API, but this dataset recipe intentionally
represents the source's one-warm-up/one-emission option.
