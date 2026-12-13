# Whole-regime holdouts for the learner comparison

**HOLD for the transfer-only variant.** Excluding the four previously
designated combinations leaves no feasible original inventory. One
substitution per removed proposal restores volume in all 16 inventories,
but only 30 of 32 synthetic comparisons pass both the point and q10
floors. Keep the [original CPU GO](../README.md) unchanged. No transfer
performance has been measured.

## The four excluded combinations

| Response | Task | Requested columns | Fresh reserved draws | Accepted |
| --- | --- | ---: | ---: | ---: |
| Periodic | Regression | 32 | 64 | 64 |
| Soft routing | Regression | 8 | 64 | 64 |
| Partition | Classification | 16 | 64 | 64 |
| Quadratic | Classification | 64 | 64 | 63 |

The exclusions refer to requested width. Actual active widths may overlap.
Use the separate 255 accepted reserved tasks for future diagnostics.
One refusal at address 1502491 stays recorded. No retry. All 256
new sources are excluded from fit ranking. Their synthetic probe results
exist for inspection. This is a retrospective design on the previous
inventories, not an untouched confirmation of a new policy.

## Why simple exclusion failed

Across 19,200 proposals, 633 matched the four combinations, including
553 of the original 16,128 deliveries. Remove them before ranking. Every
inventory has just two eligible skewed regression supplements for three
slots. Eight also lack 114 eligible alternative regression responses.
The [original audit](original.csv) returns zero fit deliveries for
infeasible blocks. Zero is a refusal to publish a partial inventory.

## Separate fit-only diagnostic

For each excluded proposal, generate one new upstream source with the
same task, mechanism and operation at a neighboring requested width.
Move 8 to 16, 16 to 32, 32 to 16 and 64 to 32. Keep its slot in the
original order. This adds 633 generated draws beyond the original
experiment. All 633 passed their filters. Reuse the frozen synthetic
ranking library and allocations. The [result](availability.csv)
changes 786 delivered identities. Each fit block contains 1,008 tasks
with the same task and response quotas as the original.

[Paired comparisons](panels.csv) reproduce both original scores per
block before inspecting the diagnostic. Classification missed on seed
38240 (84.7744% primary) and 38450 (84.77532% q10). Regression minima
were 82.5342% and 80.71916%. Do not silently drop either failed reference
or promote this diagnostic as a replacement.

## Reproduce

After [paired generation](../../paired.md) with the pinned checkout and
fixed process hash seed, use fresh directories.

```bash
python "$S/paired_transfer.py" "$O" "$W" "$O/transfer-original"
python "$S/transfer_reserve.py" "$O" "$UPSTREAM" "$O/transfer-reserve"
python "$S/paired_transfer.py" "$O" "$W" "$O/transfer-replaced" --reserve "$O/transfer-reserve"
```

[Plan and source receipt](receipt.json) · [Fit file hashes](manifest.json).
The local archive `r0-366-transfer-c5210116.zip` contains both ledgers,
the plan, synthetic task cards and hashes. Timing fields vary on regeneration.
Archive SHA-256 is `c521011647fb92f678de880eaa9dd49dc36817b76bbba2847891aed77d7eb898`.
