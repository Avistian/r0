# Replay the allocation study

Use the [previous run](../effective/run.md) through the 36940 observations.
Retain A, B, C, D, F, R, the local data paths and the pinned UP source.
C contains the corrected development grid. Use the same single-thread
settings, PYTHONHASHSEED=0 and offline environment. U must be a new path.
No external data enters the ranking or inventory selection.

```bash
set -eu
S=scripts/mixture366
U=$(mktemp -d)/balance
echo "$U"
python -m unittest discover -s "$S" -p 'check_*.py'
for step in balance balance_verify; do
  python "$S/$step.py" "$C" "$B" "$D" "$F" "$A" "$R" "$U" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
done
python "$S/balance_audit.py" "$U" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --source "$UP"
python "$S/balance_decision.py" "$U"
python "$S/balance_profiles.py" "$U" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/balance_width.py" "$R" "$U" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
for pair in 37010 37030; do
  python "$S/balance_storage.py" "$UP" "$U" --pair "$pair"
done
```

The original run overlapped raw generation, scoring, auditing and the
compact replay. The commands above serialize them. Timing, memory, trace
digests and compressed file bytes can vary. Check the source pin, address
partitions, response law, selected IDs and quantitative comparisons.

## Reconstruct the screen

The seven inventory pairs cover 36710 through 36760, 36840 through 36870
and 36910 through 36940 at intervals of ten within each range. All fourteen
are development panels here. Keep the Breadth response rules fixed. A key
gives neighborhood size (4, 12, 32), ranking mode (0 global, 1 per group),
unchanged response quota and augmented response quota. Use classification
quotas 208 through 352 by eight and 0 through 96 by eight, with sum at
most 404. Use regression quotas 152 through 296 by four, with no augmentation.
Fill the remaining slots from the six other families. Retain at least
504 unchanged and 404 other-family tasks across 672 classifications and
336 regressions.

Rank by the weakest primary or lower-tenth coverage minus the task threshold.
The other nominations maximize the weakest probe support or maximize
original responses with the coverage margin as tie-breaker. Independent
scalar selection checks all three nominations against every development
panel. The full leaderboard stores means and minima of the nine external
scores. Flags identify all nondominated rows including ties, across all
allocations and separately among those passing synthetic coverage.

## Check the confirmation

[The frozen packet](frozen.json) fixes the choices, new partitions and rule.
The auxiliary bank spans 102768 through 103007. The regular bank spans
103008 through 117407. Each reference has 1,200 anchor, 1,200 baseline
and 1,200 mix draws. Two adjacent mix blocks supply one common inventory.
The width challenge replaces ten complete 12-draw blocks with 120 auxiliary
proposals before filtering. Reserve up to 24 narrow and 30 wide deliveries
in complete 2:1 classification to regression triples. Charge each to its
response quota. Return unfilled slots to the regular pool.

Apply the quality thresholds to all 1,600 proposed classifications per
inventory. Compute primary support and the tenth percentile of 20 matched
subsamples on selected tasks. Require all four panels. The decision script
checks the ledgers against the raw proposals and recomputes raw counts.
External comparisons use 100 matched subsamples per reference. The per-ID
files count how many of 400 subsamples include at least five matching
tasks. Datasets can overlap across sources. Equal bucket assignments yield
the same score. No predictive accuracy or training consumption is measured.

The subsequent width exploration reuses panels and cannot confirm a new
winner. It sweeps both budgets in steps of three, with the same removed
blocks even at zero reservations. Thus its zero case differs from the
regular inventory. The compact replay uses the regular proposals only.

## Width sensitivity

For historical comparability the main metadata score assigns every predictor
count above 64 to one bin. An auxiliary check splits that bin at 128, 256
and 512. The 1,024-predictor regression profile can only receive support
in the original calculation. This refinement cannot increase any individual
count. Every profile at or below 64 must score identically. Check these
invariants on each matched panel, then aggregate across all 400 draws.
Neither score establishes that an individual dataset fits the learner.

## Marginal family support and batch compatibility

```bash
python "$S/balance_contribution.py" "$U"
for pair in 37010 37030; do
  python "$S/balance_batches.py" "$U" "$pair"
done
```

For each anchor point use the original inclusive support radius. Count
distinct families among selected neighbors. Credit each represented family
equally, irrespective of how many of its tasks hit that point. Count a point
as exclusive if exactly one family reached it. Distinguish original and
curved graph responses. Average fractions across 20 resamples of each of
four panels. An absent family gets zero. Check the first repeat against
the scalar report. This measures marginal support in a fixed sample.
Replacing a removed family and refitting the selector could change it.

The batch audit hashes and decodes each accepted compact file and takes
its predictor view. It counts context length, query length, active feature
count and task type as in [forward_batch](../../../../../src/r0/modules/model/lib/learner.py).
No input mask is applied. The ordered case uses the existing inventory order.
The other two columns in the report are ideal group counts with a cap on
each compatible group and a partial last group permitted. One uses the same
32-example update membership and the other can change update membership.
The final update contains 16 tasks. No optimization step is run.
