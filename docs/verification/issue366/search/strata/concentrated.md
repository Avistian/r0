# Fixed wide allocation follow-up

The balanced development winner [12, 3, 3, 3, 264, 3, 9] passed all
24 references. Its round-robin wide allocation can spread eight
classification deliveries across three bands. Each band needs five
examples in a matched subsample to count as supported. This follow-up
tests one change to that allocation and its upstream address schedule.

At design time we had seen the other eight approaches on blocks 12–14
and the balanced development scores. Exclude blocks 12–23 entirely from
this new comparison. Retain all original results. Keep development
blocks 0–11 and freeze this single rule before examining blocks 24–47.
Use blocks 24–26 for the first six references and all 24 reserved
blocks for the 48-reference decision. These panels overlap the original
experiment. The local real tables and metadata catalogs are reused
diagnostics and supply no independent learner test.

Keep the balanced lock, task split, role counts and historical ranking.
Select the fixed 24 wide offsets in concentrated.SLOTS before filtering.
Ten classification and seven regression proposals request width 96.
For classification with active width over 64 request binary targets,
replaying that same source if its cached label law differs. No retry
or replacement is allowed. Prefer accepted widths 65–128, breaking
ties by address. Keep the existing wide delivery counts of eight and
four. Keep all other proposal addresses and all nine decision checks.

Use the same inputs as [the balanced run](run.md).

```bash
for j in $(seq 0 11); do
  python "$S/historical_confirm.py" --concentrated --locked-development "$bsha" \
    "$O" "$W" "$j" "${audit_inputs[@]}"
done
for j in $(seq 24 47); do
  python "$S/historical_confirm.py" --concentrated "$bsha" "$O" "$W" "$j" "${audit_inputs[@]}"
done
python "$S/shape_decision.py" --concentrated "$O" "$O/concentrated-decision-47.json"
```
