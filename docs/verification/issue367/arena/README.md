# #367 Step 0d · TabArena v0.1 development scores

Use this panel for the five-arm comparison. The milestone protocol in #25
stays frozen. This harness has no network loader. It scores one immutable
training checkpoint at a time and never passes the real tables to training.

## Local inputs

Piotr supplies a local directory containing one `<did>.parquet` file per
included OpenML dataset ID. The [pinned descriptors](../../issue366/search/robust/tabarena.csv)
fix the IDs, row counts, predictor counts and class counts. The loader
checks the descriptor file hash and selects widths up to 256. That leaves 29
binary, 7 multiclass and 12 regression datasets. Bioresponse, hiva_agnostic
and QSAR-TID-11 are excluded. The common learner may still have 512 slots.

Each Parquet file must have exactly the predictors in original order and a
single target column named `target` (or a common name supplied with
`--target`). Omit saved index columns. Store categories as strings,
dictionary columns or booleans. Numeric columns are continuous. Use nulls
or floating NaNs for missing features. Labels must be complete. Positional
row order and file hashes must match across arms. The descriptors do not
authenticate the table contents. Check the operator's source hashes before
using a result for selection.

## CPU replay

From the repository root with the installed environment, set `TABLES` to
the local folder and `CHECKPOINT` to the exact completed `step-*` directory.
Specify a new output file for every evaluation.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PYTHONPATH=src python scripts/mixture367/evaluate_arena.py \
  --tables "$TABLES" --checkpoint "$CHECKPOINT" --arm "$ARM" --out arena-result.json
```

The [CLI](../../../../scripts/mixture367/evaluate_arena.py) loads verified
weights on CPU by default. It records the checkpoint and weight hashes,
model configuration, device, training seed, run ID, optimization settings,
consumed task and query counts and update number.
Only update 2,500 decides the pilot. Compare the same dataset IDs, split
hashes, source hashes and baseline losses before comparing arms.

For a completed full run, set `RUN` to the directory containing
`measurement.json`. Score the full series with one command.

```bash
PYTHONPATH=src python scripts/mixture367/evaluate_arena.py \
  --tables "$TABLES" --arm "$ARM" --run "$RUN"
```

Fresh v2 runs retain the exact initial weights before any update or
source consumption. The CPU evaluator writes `score-0.json` first, then
reports for 625, 1250, 1875 and 2500. Legacy v1 runs have four reports.
The evaluator checks run ID, step and manifest hash. An incomplete panel
allows the remaining evaluations to run and leaves the command with exit
code 1. Existing reports are never overwritten. The timing probe stays
at one checkpoint after 200 updates.

## Reading the result

- A new NumPy generator seeded with 367 permutes positional indices once
  for each table. At 4,096 rows or above use 3,072 context and 1,024 query
  rows. Below 4,096 use up to 2,560 sampled rows, take the floor of 60%
  for context and use the remainder as queries. The sample cap preserves
  the ratio while keeping queries at or below 1,024. Full source row count
  and missingness determine slices, including rows outside this sample.
- The [table loader](../../../../src/r0/modules/comparison/lib/arena.py)
  creates an episode. Only the predictor view reaches r0. Context labels
  define class order. The [frozen recipes](../../../../src/r0/modules/comparison/lib/predictors.py)
  fit on the same context. Query targets enter scoring alone. A class
  missing from context or a refusal by a frozen baseline is reported
  without resampling or changing the recipe.
- [Scores](../../../../src/r0/modules/comparison/lib/arena_scores.py) use
  summed squared probability errors per row (Brier) or RMSE. The fields
  `simple`, `boosted_tree` and `r0` are these losses. Classification log loss
  is secondary. Skill is `(simple - r0) / (simple - boosted_tree)`.
  A nonpositive denominator produces `NONPOSITIVE_DENOMINATOR`, retains
  losses and excludes that dataset from all score averages.
- `primary` gives equal weight to the three task means. `overall.mean_skill`
  gives equal weight to each scored dataset. Companion metrics include
  strict wins against boosted trees and average rank among all three
  predictors with tied ranks averaged. An empty slice has null metrics.
- `INCOMPLETE` with a null primary and exit code 1 means at least one
  refused dataset or a missing task mean. Inspect `refusals` and
  `datasets` before using any metrics. Per-dataset hashes identify the
  source bytes and ordered split. The output contains no row arrays.

[CPU fixtures](../../../../tests/comparison/test_arena.py) exercise the
three task types, fixed splits, compact training parity, denominator
flags, tied ranks and a missing panel. Actual panel scores and GPU
performance are **NOT MEASURED**.

## Watch evaluation in worker logs

Set `ARM` to native, history, revised-split, nine-wide or equal-weight.
The arm is a display label. Verify the checkpoint digest against the
arm's training receipt. The script reads seed and update from that
checkpoint. Run the evaluation command for each desired retained step
and arm with a fresh output path and stderr visible. This is a separate
operator step after checkpoint publication. Only update 2,500 counts for
the lock-in decision.

Each `eval_dataset` line shows position, dataset ID, task, status and
available losses and skill. A refused table has no score. A nonpositive
baseline gap shows `NONPOSITIVE_DENOMINATOR` and skill `NA`.
The eight `eval_slice` lines cover the task types, width, missingness
and large tables. The last `eval_summary` line includes task-balanced
primary skill, coverage, exclusions, refusals, mean Brier, log loss,
RMSE, win rate and mean rank. `primary=NA` prevents selection on an
incomplete panel. The separate mean skill over all valid datasets
weights each dataset equally. It is not the primary score.

The script flushes stderr immediately. It never writes raw rows, targets,
prediction vectors, local paths or exception text into progress lines.
Keep the separate JSON record for exact values, refusal details and hashes.

## Calibration and local per-query audit

Classification also reports r0 accuracy and top-label expected calibration
error (`ece`). Following [V19](../../../validation-model.md), sort by maximum
probability with stable ties, split into 15 equal-mass bins (fewer for fewer
queries) and weight each absolute accuracy–confidence gap by its row share.
Regression `mae` uses the same decoded predictions in original target units
as RMSE. These companions do not affect selection. Their slice and overall
means weight each applicable scored dataset equally.

By default the CLI saves only the summary. To retain private evidence,
choose an existing local directory outside the repository and any sync or
artifact folder. Set `RUN` to a unique arm, training seed and step combination.
Use fresh paths for each evaluation.

```bash
PYTHONPATH=src python scripts/mixture367/evaluate_arena.py \
  --tables "$TABLES" --checkpoint "$CHECKPOINT" --arm "$ARM" \
  --out "$LOCAL/$RUN.json" --queries "$LOCAL/$RUN.queries.json"
sha256sum "$LOCAL/$RUN.json"
```

Record the summary file hash independently at evaluation time. Its
`query_evidence.sha256` pins the exact private file bytes. The private file
is created exclusively with mode 0600. It binds the canonical summary
before adding `query_evidence`, the arm, run, seed, step, checkpoint and
weights. For each evaluated dataset it contains source and split hashes,
ordered positional query IDs, targets and predictions from all three
predictors. Classification vectors follow the stored class order.
It contains no predictor features or context rows. Keep this file local.
Never include it in logs, artifact uploads or PRs.

For two arms evaluated at the same training seed and step, set `REF` and
`CAND` to their run names and supply the recorded summary hashes.

```bash
PYTHONPATH=src python scripts/mixture367/audit_queries.py \
  --reference "$LOCAL/$REF.json" "$REF_SHA" "$LOCAL/$REF.queries.json" \
  --candidate "$LOCAL/$CAND.json" "$CAND_SHA" "$LOCAL/$CAND.queries.json" \
  --out "$LOCAL/$REF-vs-$CAND.json"
```

The [audit](../../../../scripts/mixture367/audit_queries.py) verifies both
bindings, regenerates split IDs, checks targets, class order and baselines
match, and recomputes Brier, RMSE, MAE, accuracy, ECE and normalized skill.
Log loss comes from the pinned summary because logits are not retained.
Deltas are candidate minus reference. Incomplete panels retain a null
primary delta and return exit code 1. This verifies consistency with the
pinned results. Check source ownership and training exposure separately.
[Private evidence tests](../../../../tests/comparison/test_arena_queries.py)
use authored CPU fixtures only.

## Context profile (v2)

Fresh #367 runs use `a100-context-v2`. Keep the probe and all arms on
the same profile. Existing checkpoints retain their original forward
path and scores. Start a fresh run for v2. The source schedule, pool
hashes, exposure and dollar caps stay unchanged.

- Native, History and Nine-wide used ten as a capacity. Their training
  adapter now takes the declared labels present in context, in source
  order, and rejects any query label outside that vocabulary. Equal-weight
  has an explicit per-task vocabulary and can have query-only labels.
- A Gaussian kernel over context-standardized features reads context
  labels directly. Classification uses smoothed log probabilities and
  regression uses a standardized local mean. The transformer learns
  residual logits or quantile offsets from normalized row representations.
  New heads start at 2% of their previous weight scale. A useful prediction
  at initialization is possible. Compare to initialization to measure the
  contribution from training.
- Peak learning rate is 0.0003 with cosine decay after 20 probe or 125
  screen warmup updates. Each checkpoint tests both signs of a balanced
  synthetic rule. The worse mean squared error divided by the constant
  baseline error must be below one for both binary and regression tasks.
  This smoke test detects collapse, and says little about generalization.
- Read `median_skill`, `win_rate_vs_simple` and `min_baseline_gap` alongside
  the frozen mean. A tiny positive baseline gap can dominate the mean.
  These diagnostics do not change the selection rule or remove any table.
