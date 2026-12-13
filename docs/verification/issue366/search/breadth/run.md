# Replay the four plans

Use the [previous experiment](../selection/run.md) with its B, D, F and Q
directories, pinned source UP, environment, CPU thread limits and local data
paths. Keep generated records local. Start with an empty A.

```bash
set -eu
S=scripts/mixture366
A=$(mktemp -d)
echo "$A"
python "$S/check_breadth.py"
python "$S/breadth_draw.py" "$A" "$B" "$D"
mkdir "$A/grid"
ln -s ../context "$A/grid/context"
python "$S/breadth_screen.py" "$A/grid" "$B" "$D" "$F"
python "$S/breadth_rank.py" "$A"
python "$S/breadth_decision.py" "$A" --freeze
python "$S/breadth_external.py" "$A" "$B" "$D" "$F" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/breadth_arena.py" "$A" "$B" "$D" "$F" "$A/tabarena-51.csv"
python "$S/breadth_frontier.py" "$A" "$Q"
python "$S/frontier_check.py" "$A/combined"
python "$S/frontier_view.py" "$A/combined/frontiers" "$A/coverage.html" --shortlist "$A/frozen.json"
python "$S/breadth_replay.py" "$A" "$B" "$D" "$F"
python "$S/upstream.py" "$UP" "$A/native" --start 73248 --count 14400 --workers 6
for seed in 36840 36850 36860 36870; do
  python "$S/breadth_confirm.py" "$A" "$seed"
done
python "$S/breadth_audit.py" "$A" "$B" "$D" "$F" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/breadth_decision.py" "$A"
python "$S/breadth_replay.py" "$A" "$B" "$D" "$F" --fresh
```

The corrected screen reproduces [corrected.json](corrected.json).
The [historical freeze](frozen.json) was pinned before confirmation.
The original radius query missed inclusive boundary ties. Computing distances
directly changed 544 behavior cells across the grid. The four settings, primary
and lower tenth scores and all open comparisons stayed identical. All six
development panels now agree with independent scalar checks. Compare task
identities and numeric results across machines. Timings and raw ledger hashes
can differ. Do not mix receipts across runs.

Open the HTML locally in a browser with gzip DecompressionStream support.
Select Frozen plans to compare the four. The complete CSVs sit beside the
30 frontier CSVs in combined/frontiers. Filter leaderboard-6.csv on
TabArena_classification equal to 29.128333 to recover all 450 ties.
