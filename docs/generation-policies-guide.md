# New generator policies in Colab

Open [generation-policies.ipynb](../notebooks/generation-policies.ipynb) for small
CPU runs pinned to `94c5ee4c0f8c5a4d9b132f519a15ea8930fd9efc`. It supplements the
[broad campaign notebook](../notebooks/generation-campaign.ipynb); it does not
replace the campaign's explicit family floors or 100M plan.

## First run and recovery

1. Run setup in a fresh runtime. Installation uses the pinned repository and its
   locked environment, separate from the notebook kernel.
2. Mount Drive and choose a persistent output directory. Use one coordinator.
3. Run the helper, select a preset and generate. Repeat generation to verify that
   committed tasks are skipped. Keep the source pin and request unchanged.
4. After a reset, rerun setup, mount and helper, then select the same preset and
   output. An interrupted uncommitted task may be recomputed. Preserve all run
   files, not just dataset ZIPs.

The eight presets cover sampled observation regimes, simulator-driven MNAR,
independent/correlated probability forests, structure-only tree coupling,
per-task forest sampling and fixed/sampled actual-population forest controls.
See the [forest controls guide](issue-29-forest-resampling.md).
Each writes to its own subdirectory. For a modified request, create a new config
and output directory. Read the [probability-forest contract](issue-29-probability-forests.md)
for class vocabulary, pooling, emission and correlation semantics. A sampled
observation variant of a frozen mechanism is not automatically an independent
source dataset.

## Optional mixing examples

The cost example plans 14 tasks in six shards using authored cost estimates.
Repeat the entire cell to resume; estimates do not establish actual runtime or
storage bounds. Replace them with representative pilot measurements before
using them for a compute allocation decision. See the
[cost policy contract](issue-30-cost-aware-allocation.md).

The adaptive example has three rounds of four proposals, with two shards per
round. Generate and inspect ROUND 0, then advance. Set ROUND to 1 and repeat,
then ROUND 2. Resume an unfinished round before advancing. If interrupted during
advance, repeat the same advance cell with the old round selected. It seals the
old source and publishes the successor deterministically. Keep state files
outside round directories and retain predecessors for provenance. Do not rerun
generation into an already sealed predecessor. The final example round has no
further update; the advance cell seals it with `seal_coverage` instead. Repeating
that final seal is safe; generating into the sealed round is refused. See the [adaptive contract](issue-30-adaptive-coverage.md).

These policies use counts and estimates, not model-quality feedback. The notebook
runs bounded examples only; no cell launches 100M tasks. Follow the campaign guide
to measure representative resources, inspect failures and diversity, select
explicit source/regime quotas and retain stable global IDs before scaling.

## Verification boundary

Local execution can check the actual generation, planning, inspection, resume and
advance cells against the existing CPU environment. It cannot prove hosted
installation, Drive durability, reconnect behavior or GPU execution. Those hosted
checks remain NOT_RUN. Perform a small reset drill in Colab before trusting a
long run; no several-hour 100M completion claim is established.
