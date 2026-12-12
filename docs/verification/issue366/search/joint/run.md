# Replay the paired search

Start with the [numeric replay](../numeric/run.md). Retain C, B, D, F, A,
R, U and W, the pinned upstream tree UP and the five existing local input
paths. Keep the offline environment and single-thread numerical libraries.
Use an empty O. No protected files, network access or GPU are needed.

```bash
set -eu
export PYTHONHASHSEED=0
O=$(mktemp -d)
echo "$O"
S=scripts/mixture366
python -m unittest discover -s "$S" -p 'check_*.py'
python "$S/joint_grid.py" "$C" "$B" "$D" "$F" "$A" "$R" "$U" "$W" "$O"
python "$S/joint_rank.py" "$O"
python "$S/joint_open.py" "$C" "$B" "$D" "$F" "$A" "$R" "$U" "$W" "$O" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
for j in $(seq 0 47); do
  python "$S/upstream.py" "$UP" "$O/bank$j/native" --start $((201600+7200*j)) --count 7200 --workers 5
  python "$S/joint_validation.py" "$O" "$W" "$j"
  python "$S/joint_audit.py" "$O" "$W" "$j" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
done
python "$S/joint_progress.py" "$O" "$W" "$O/report"
```

The loop describes the planned maximum. To reproduce a partial report,
use the completed block indices in its progress receipt. The first run
pipelined independent raw generation, scoring, synthetic checks and open
audits. The replay runs them serially. Time and memory readings will vary.
A block contributes two comparisons to a common delivered inventory.
Count the inventory once when computing paired differences.

## Verification

- Compare clf.json, reg.json and grid1/quotas.csv byte for byte with the
  retained files. Join quotas-0.csv with the data rows of quotas-512.csv. Re-running joint_rank.py checks the two shortlists.
- Compare classification settings row zero against candidate 6 on each
  of the 18 earlier numeric panels. Compare the nominal classification
  coverage, tenth percentile, median probe score and five external metrics.
  External panel files store sums over 100 draws.
- For regression, joint_open.py checks three selections on every panel
  against scalar context and metadata comparisons. The 75 unconstrained
  controls are excluded from the constrained leaderboard.
- Inspect bank0/audit/control-delivery.csv. Join on address and identity
  with the breadth records in both choices.jsonl files. Recompute the
  accepted count and delivered shares. Rejected proposals stay in the
  denominator for weak classifications and ExtraTrees.
- Joint progress checks for repeated source hashes against the earlier
  14,400 numeric sources and across completed blocks. It reports gaps
  separately for synthetic and external evidence. Missing blocks contribute
  no score. Run with a fresh report directory for each snapshot.
