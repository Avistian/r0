# Larger synthetic reference library

The first comparison used eight historical synthetic panels. This
sensitivity check fits each development inventory on those eight plus
44 additional synthetic panels. The latter come from the other 11
development inventories, two anchors and two baselines per inventory.
Both scoring references and both control references from the current
inventory stay out of its fit. The script checks source hashes for
overlap. Feature distances and the greedy update are unchanged.
Neither real data nor the reserved synthetic references participate.

Use the [concentrated schedule](concentrated.md) with 12 wide examples,
three narrow, three masked and three skewed. Try 264, 268 and 272
unchanged classification responses. Use the same six classification
and 12 regression ranking laws. Require all 24 development references
and both a better minimum and a better average margin than the frozen
concentrated rule before attempting confirmation.

Of 144 feasible combinations, 96 passed all references. The best
[policy](crossfit-precise-lock.json) raised the mean margin from
2.6916 to 2.9807 percentage points. The minimum tied at 0.61567
points. **Do not advance.** The first comparison of unrounded grid
scores to rounded control scores incorrectly indicated a gain of
0.000022 percentage points. That decision was discarded before
confirmation. Each reference has a known common size n. Restore
primary coverage as a count over n and the tenth percentile as a
count over 10n because the 20 repeats interpolate the second and
third observations with weights 0.1 and 0.9. Reject discrepancies
larger than the six-decimal rounding error.

A separate sensitivity check changes the number of wide deliveries to
nine. Keep three narrow examples, with three each of masked and skewed
or six of one and three of the other. The 1,200-draw schedule, total
deliveries, thresholds and reference splits stay fixed. Only blocks
32–47 may be used for new confirmation. Keep the first six references
and the entire 32-reference comparison separate.

```bash
for j in $(seq 0 11); do
  python "$S/crossfit.py" "$O" "$W" --block "$j"
  python "$S/crossfit.py" "$O" "$W" --reduced --block "$j"
done
python "$S/crossfit.py" "$O" "$W"
python "$S/crossfit.py" "$O" "$W" --reduced
```

## Nine-wide result on development

Of 432 feasible policies, 372 passed all 24 development references.
The [frozen rule](reduced-lock.json) reserves nine wide, three narrow,
three masked and six skewed deliveries. The last three parameters
are 264 unchanged classification responses, label 2 for classification
and label 4 for regression. Its worst margin improved to 0.78358
percentage points and its average to 3.05450. It qualifies for fresh
confirmation. This decision used only synthetic evidence.

The earlier [12-wide decision](concentrated-decision-26.json)
on six references remains HOLD. It passed volume, shares, source,
upstream timing, local feature gains, both housing comparisons and
metadata. Classification tenth percentile coverage in block 24
was 84.44861%. This block cannot confirm a successor.

Reconstruct the nine-wide choice with the same audit inputs as in
[the original replay](run.md). The development fit uses 52 synthetic
panels. The reserved fit uses 56, including all 48 development anchor
and baseline panels. Confirm the lock before each comparison.

```bash
sha=$(sha256sum "$O/reduced-lock.json" | cut -d' ' -f1)
for j in $(seq 0 11) $(seq 32 47); do
  python "$S/reduced_confirm.py" "$sha" "$O" "$W" "$j" "${audit_inputs[@]}"
  flags=()
  if (( j < 12 )); then flags+=(--locked-development); fi
  python "$S/history_interactions.py" --reduced "${flags[@]}" "$O" "$W" "$j"
done
python "$S/history_report.py" --reduced --locked-development "$O" "$O/reduced-locked-report"
python "$S/history_report.py" --reduced "$O" "$O/reduced-reserved"
python "$S/shape_decision.py" --reduced "$O" "$O/reduced-decision-47.json"
```
