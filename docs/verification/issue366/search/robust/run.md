# Replay the two searches

Use the existing verification environment, pinned local upstream checkout
and external environment from [the original protocol](../../run.md).
For the optional audits, use the five existing cache and descriptor paths
from [the previous audit](../weighted/run.md). No training, network access
or real records are needed for synthetic selection. Allow several GiB for
raw banks. Keep the output root outside the checkout. The command that runs
upstream requires the local upstream Python dependencies on its path.

```bash
set -eu
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
S=scripts/mixture366
D=docs/verification/issue366/search/robust
R=$(mktemp -d)
echo "$R"
python "$S/check_robust.py"
python "$S/upstream.py" "$UP" "$R/native" --start 36000 --count 10800 --workers 7
python "$S/robust_control.py" "$R"
python "$S/robust_draws.py" "$R"
python "$S/robust_search.py" "$R"
python "$S/robust_report.py" "$R" "$R/review"
python "$S/robust_replay.py" "$R" "$R/review"
python "$S/robust_tasks.py" "$R" select
python "$S/upstream.py" "$UP" "$R/next/native" --start 46800 --count 3600 --workers 7
python "$S/robust_tasks.py" "$R" draw
python "$S/robust_tasks.py" "$R" test
python "$S/robust_final.py" "$R"
python "$S/arena366.py" "$R" "$D/tabarena.csv"
python "$S/arena366.py" "$R" "$D/tabarena.csv" --split
python "$S/robust_report.py" "$R" "$R/review" --external "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/robust_final.py" "$R" --external "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
```

Files are created exclusively. Use a fresh directory for a second run.
Compare identities and rates. Ledger hashes include machine-specific time
and RSS, so compare those hashes within a run. Cost breaks otherwise exact
ties in round one, and can change the order of near-equivalent recipes.
The retained [selection](frozen.json) and [second selection](tasks.json)
fix the choices used here. On the original ledgers, rerun replay in a
copy with replay.json removed. It rebuilds the first three reports, compares
their hashes, reconstructs the fallback inputs and targets, checks admission
and identities, then materializes accepted episodes. A generation refusal
only has a receipt. It cannot supply an episode.

## Recipe and partitions

Each panel has 1,200 independent native anchor addresses, 1,200 native
comparison addresses and 1,200 paired candidate addresses. In order, the
blocks start at 36000, 39600, 43200 and 46800. Add 3660000 for upstream
seeds. The four catalogue seeds are 36710 through 36740 in steps of ten.
Each supplies 120 additional attempts shared by the two substitution plans.
Addresses cycle through widths 8, 16, 32, 64 with one regression per three
requests. The observed width can be smaller. Each table uses 614 context
and 410 query rows. Scored tables include filter rejections. Accepted
episodes are materialized locally. No learner consumption is measured.

Start with [these weights and settings](../weighted/incumbent.json).
Read digits in the order graph-augmented, additive, quadratic, periodic,
soft-routing, partition, factor. The corresponding proposal weights are
52, 9, 5, 4, 22, 6, 2 percent before catalogue substitutions.

* 0 uses the earlier response and input law.
* 1 drops the added missingness while preserving the previous target.
* 2 uses upstream features with a nonlinear response, randomized coefficients
  and noise, and skewed context quantiles for classification. Graph regression
  keeps its upstream target. Factor 2 changes the inputs as well as the response.

The graph and factor slots have two choices each, the other five have three.
The prefix none keeps the seven slots. [plus6](../weighted/plus6.json) or
[balanced6](../weighted/balanced6.json) replaces six percentage points of
non-core slots using the existing seeded allocation and argmax labels.
There is no outcome-dependent refill. Variants share input addresses.
The 2,916 settings share draws and are correlated.

## Scoring and promotion

For each task, match accepted sample sizes to the smaller reference pool.
Repeat the original eight-descriptor third-neighbor test with permutations
366–385. Each bit represents a covered anchor. Combining the bits of selected
tables reproduces the scalar predicate. The screen checks every 97th code
and the last per branch against the scalar implementation at seed 366.
The small counterexample test also checks the last permutation and rejections.

Rank by the smallest margin across discovery panels and gates. Coverage uses
the 10th percentile across permutations, ET and weakness use all scored
classification draws. Resolve ties by summed deficits, worst coverage margin,
worst mean classification coverage and cost. The two-panel winner can be
vetoed by a worse minimum margin than the prior fallback on 36730. Other
finalists cannot be promoted on 36730. Report seed 366 as the primary sample
and keep the extra robustness criterion separate from issue thresholds.

The second search reuses all three panels for discovery. Only 36740 remains
fresh. Maximize the worst margin separately for classification and regression,
then the smaller lower-tail coverage and the smaller mean across panels.
Combine at fixed task slots. This separable objective needs two rankings of
2,916 choices. It does not measure millions of independent mixtures. Require
strict improvement over the first winner on both minimum margin and primary
classification coverage on 36740 to change the fallback. No external
descriptor or real audit score enters either ranking.
