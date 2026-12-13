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
