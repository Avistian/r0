# Last paired test after the 32-reference miss

Use the nine-wide rule as an unchanged control. Hold the proposal
schedule, ranking library, weights, response counts, delivery size
and supplemental totals fixed. Change only the split of the reserved
shape examples. Move one masked and one skewed table to regression.
Both policies must meet the original gates. Record missing deliveries
as failures without substitutions.

| Reservations | Wide | Narrow | Masked | Skewed |
| --- | ---: | ---: | ---: | ---: |
| Nine-wide classification | 6 | 2 | 2 | 4 |
| Nine-wide regression | 3 | 1 | 1 | 2 |
| Revised classification | 6 | 2 | 1 | 3 |
| Revised regression | 3 | 1 | 2 | 3 |

The revised schedule responds to the prior classification miss. No
observed reference may count as fresh confirmation. Reproduce the
original rule on development blocks 0–11 and verify identical delivery
ledgers. Use extension blocks 48–63 for both rules, with two new
references per block. The six-reference decision covers 48–50. The
full decision includes those six. The predecessor's original HOLD is
permanent evidence. Real tables remain reused diagnostics. Leave the
protected protocol, paid runs and training settings untouched.

Use the [same environment and local inputs](run.md) and the existing
[fit library](crossfit.md). The extension uses new ordinary addresses
720000–835199. Wide addresses start at 605760 and shaped addresses
at 656160. Verify disjoint raw hashes across all 64 inventories.

```bash
python "$S/wide_joint.py" "$UPSTREAM" "$O" 48 64
python "$S/shape_joint.py" "$UPSTREAM" "$O" 48 64
for j in $(seq 48 63); do
  python "$S/upstream.py" "$UPSTREAM" "$O/bank$j/native" \
    --start $((720000+7200*(j-48))) --count 7200 --workers 6
  python - "$O" "$W" "$j" <<'PY'
import sys
from pathlib import Path
from joint_validation import checked
o, w = map(Path, sys.argv[1:3])
j = int(sys.argv[3])
checked(o / f"bank{j}", w, j, build=True)
PY
  python "$S/wide_classes.py" "$O" "$j"
  python "$S/stratified.py" "$O" "$j"
done
for j in $(seq 0 11) $(seq 48 63); do
  python "$S/paired_shapes.py" "$O" "$W" "$j" "${audit_inputs[@]}"
  if [[ "$j" == 50 || "$j" == 63 ]]; then
    python "$S/paired_shapes.py" "$O" "$W" "$j" "${audit_inputs[@]}" \
      --decision "$O/paired-decision-$j.json"
  fi
done
```

## Development replay

The revised rule and nine-wide each passed all 24 development
references. The [paired summary](paired-development/summary.csv)
reports 86.61% worst primary classification coverage for the revision
versus 85.82% for nine-wide. Worst tenth percentile classification
coverage fell from 85.78% to 85.43%. Worst primary regression coverage
fell from 83.18% to 81.35%. These are tradeoffs on development only.
The [changes](paired-development/changes.csv) compare the actual
delivery identities after checking all proposals and acceptances.
The [independent recount](paired-development/primary-direct.csv)
uses direct distances and the same subsampling seeds. Both rules
receive an interaction probe on the same address priorities.

After each completed block and then once per split, run

```bash
for j in $(seq 0 11) $(seq 48 63); do
  python "$S/paired_recount.py" "$O" "$j"
done
python "$S/paired_report.py" "$O" "$O/paired-dev-summary" --development
python "$S/paired_report.py" "$O" "$O/paired-reserved-summary"
```

All summaries use primary for the revision, nine for the prior
nine-wide rule, control for candidate 6 and native for the upstream
baseline. Coverage columns are minima. Other feature and catalog
measures are means. Incomplete pairs block the matched aggregate.
