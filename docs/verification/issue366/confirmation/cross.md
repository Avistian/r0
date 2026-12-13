# How often does the result survive a different reference?

**Keep History alongside Revised split and Nine-wide in #367.**
On blocks 48–63, History cleared both coverage floors in 512/512
pairings. Its 2,400 proposals per inventory are twice the budget of
the other two. The worst classification tenth percentile was 85.11%,
only 0.11 percentage points above the floor.

[All 27 results](cross.csv) · Misses by inventory [1](cross-blocks-0.csv) · [2](cross-blocks-1.csv) · [3](cross-blocks-2.csv) · [4](cross-blocks-3.csv)
· [Follow-up design](cross-plan.md) · [Original assigned results](README.md)

## Same source blocks, different budgets

| Recipe on blocks 48–63 | Proposals | Passes / 512 | Mean classification | Mean regression |
| --- | ---: | ---: | ---: | ---: |
| Revised split | 1,200 | 490 | 88.70% | 87.12% |
| Nine-wide | 1,200 | 494 | 88.69% | 87.08% |
| History | 2,400 | 512 | 90.70% | 90.53% |
| Incumbent | 2,400 | 508 | 89.48% | 90.57% |
| Candidate 6 | 2,400 | 459 | 87.99% | 89.16% |

The extension includes the full retained set from [#386](https://github.com/Avistian/r0/pull/386)
plus [History](https://github.com/Avistian/r0/pull/390). In the CSVs
`primary` denotes Revised split, `nine` denotes Nine-wide, and `mix-6`
is the historical challenger. The 48-family control is separate.
Keep every open-data alternative available. This screen measures
synthetic feature coverage only. OpenML and TabArena catalog results
and source width limitations retain their earlier interpretation.

## Different source blocks

Each schedule faced all 32 fresh anchors at the same matched counts as
the assigned experiment. Crossing the 16 **fresh** Revised split
inventories (70–85) gave 502/512. Eight pairings missed classification
and two missed regression. All 32 originally assigned comparisons passed.
These different denominators explain why a successful paired check
leaves uniform coverage on HOLD.

The six preserved historical leaders used blocks 32–47. History passed
511/512 and Concentrated passed 479/512. Exposure, Dense, Strata and
Route passed 464, 286, 266 and 214 respectively. Retain the original
decisions from [#387](https://github.com/Avistian/r0/pull/387). These
are different source inventories from the extension.

## Audit

This is a follow-up after the assigned results were known. No weights
or deliveries changed. Each of the 432 schedules contributes 32 pairings.
Neither the 512 cells per row nor the 13,824 cells overall represent
independent trials. Native has 32 panel-specific baselines and passed
30/32. Repeating those baselines 16 times would add no information.

The [dense calculation](../../../../scripts/mixture366/fresh_cross.py)
uses accepted deliveries ordered by address. It rechecks all original
assignments. A [second implementation](../../../../scripts/mixture366/fresh_cross_check.py)
recomputed both task scores and their tenth percentiles using KD-trees
for all 13,824 pairings. All matched. The comparison uses the full
feature widths before any learner-specific cap. Equal learner exposure,
width compatibility and predictive value still need separate checks.

After [recounting the original archive](run.md), set `CROSS` to
`r0-366-cross-fdd0a97c.zip` in the operator's Downloads directory.
Its SHA-256 is `fdd0a97cb357af6847835096332a6973c568c387fbb7412ae910c99a433240d1`.
The archive contains synthetic feature vectors, selected identities and
all individual comparison rows.

```bash
C=$(mktemp -d)
python -m zipfile -e "$CROSS" "$C"
(cd "$C" && sha256sum --quiet -c SHA256SUMS)
python "$S/fresh_cross_check.py" "$R" "$C/cross" 6
cmp "$C/cross/cross.csv" "$D/cross.csv"
awk 'FNR > 1 || NR == 1' "$D"/cross-blocks-?.csv > "$C/all.csv"
cmp "$C/cross/cross-blocks.csv" "$C/all.csv"
```

With the original local search root `O`, numeric root `W`, paired
inventories, open-challengers and open-preserved ledgers, reconstruct
the dense calculation into an unused directory.

```bash
python "$S/fresh_cross.py" "$O" "$W" "$R" "$C/rebuilt" 6
cmp "$C/rebuilt/cross.csv" "$D/cross.csv"
cmp "$C/rebuilt/cross-blocks.csv" "$C/all.csv"
```
