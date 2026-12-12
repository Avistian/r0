# Reproduce the inventory comparison

Use the [previous run](../frontier/run.md) with its B and F directories,
local upstream dependencies, thread settings and five cache or descriptor
paths. Q is a fresh directory. The pinned earlier CSVs must match their
[manifest](../frontier/manifest-6.json). Real records stay in local caches.

```bash
set -eu
S=scripts/mixture366
Q=$(mktemp -d)
echo "$Q"
python "$S/check_diversity.py"
python "$S/diversity366.py" "$B" "$F" "$Q/expanded"
python "$S/upstream.py" "$UP" "$Q/native" --start 66048 --count 7200 --workers 7
python "$S/diversity_draw.py" "$Q"
python "$S/diversity_audit.py" "$Q" "$B" "$F" "$Q/development" --discovery
python "$S/diversity_audit.py" "$Q" "$B" "$F" "$Q/fresh"
python "$S/diversity_replay.py" "$Q" "$B" "$F"
python "$S/diversity_audit.py" "$Q" "$B" "$F" "$Q/dev-external" --discovery --external "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/diversity_audit.py" "$Q" "$B" "$F" "$Q/fresh-external" --external "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/diversity_frontier.py" "$Q" "$B" "$F" "$Q/combined" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/frontier_view.py" "$Q/combined/frontiers" "$Q/coverage.html"
```

Open coverage.html offline and filter the full list for
`pool/2111112/relative/1008`. Switch to the six-panel combined
passing frontier. The synthetic leader drops out because the pooled
fallback improves some external counts without losing any others.
Inspect [passing_all-6.csv](passing_all-6.csv) for the four remaining
settings. Never sum overlapping dataset counts.

## How to rebuild the selection

Use [the base weights](../weighted/incumbent.json) on each 1,200-draw
schedule. For each of 12 slots, permute 100 assignments with RNG seed
[36604, slot]. Candidate indices start at the offset plus 6,000. Sort
by ascending address before pooling. Reference and native comparator
blocks start at the offset plus 3,600 and 4,800. The [recipe](best.json)
records the two fresh offsets. Pairs use consecutive development panels
36710–36760 and the disjoint confirmation panels 36810 and 36820.
The two confirmation references share a single selected inventory.
Inputs use the same upstream snapshot, 614 context and 410 query rows.

[The two response assignments](../robust/run.md) use the same seven
slot weights. After normal ET filtering, process classification and
regression separately. Use the eight context feature descriptors from
the synthetic support calculation. Scale by candidate standard deviations
with the same componentwise floors. Never use a reference descriptor,
query score, probe prediction or real example in the selection function.

For the winning method, compute squared Euclidean distances. For each
candidate i let h be its squared distance to its 12th other neighbor,
floored at 1e-10. Set similarity to candidate j to exp(−distance² / h),
zero below .001. Repeatedly add the candidate maximizing the sum of
improvements in best similarity across all candidates. Break ties in
bank order. If gains fall below 1e-8, fill from the remaining indices
using permutation seed 36801. Keep 672 classification and 336 regression
records and restore bank order. Charge all 2,400 draws.

The 110 comparisons cross the two response assignments, five inventory
sizes and 11 methods. Controls include random sampling, farthest first,
four ways of removing high-density points, three neighborhood sizes for
greedy set coverage and two soft similarity methods. Rank by minimum
margin over primary and lower-tenth coverage for both tasks across six
comparisons. ET and weak counts apply to all raw classifications.
Volume applies to delivery. A 60-setting preliminary run covered the
first six methods. Its random leader missed the lower-tenth floor.
The expanded ranking was frozen before fresh scoring. The development
CSV uses the response prefix none. Explorer IDs use the prefix pool
for these same delivery policies.

## Inspect the evidence

Read a pair audit alongside both reference reports. For example, the
[36810 audit](36810-audit.json) contains the denominators for both
[36810](36810.json) and [36820](36820.json). The selected and random
blocks describe delivery only. The raw candidate blocks show both
sides of filtering on each half. Worker time omits selection and
benchmark scoring. Selection time is reported separately. An earlier
report counted accepted inventory in the throughput numerator. The
corrected audit uses actual deliveries. Development delivery lists
matched byte for byte after recomputation.

Replay checks raw-input hashes, addresses, target identities, descriptors,
class counts, acceptance and rejection reasons. It recomputes all four
delivery lists and reconciles family and shape totals. The [frontier
verification](verified.json) includes 568 earlier values plus 108 new
comparisons to scalar implementations. All new schedules are audited
against the same reference sample sizes. Timings and hashes containing
timings vary on regeneration. The raw tables and full delivery lists
stay outside the public repository.
