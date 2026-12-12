# Reproduce the short panels

Use the [weighted setup](../run.md). These are frozen comparisons and do
not revise the selection rule. All profiles use the original requested widths
8, 16, 32, 64. Every panel has an independent native anchor, native reference,
seven-family base and common catalogue bank for the two replacement recipes.
The base always gets 1,200 addresses. Each of the 120 extra catalogue addresses
is used only where requested. The 64 queries are disjoint from the context.
No descriptor calculated at context 614 is reused for a shorter context.

| N | Upstream start | Control seed | Comparison |
|---:|---:|---:|---|
| 192 | 21600 | 36670 | First |
| 256 | 25200 | 36680 | First |
| 384 | 28800 | 36690 | First |
| 192 | 32400 | 36700 | Repeat |

```bash
S=scripts/mixture366
D=docs/verification/issue366/search/weighted
for spec in '192 21600' '256 25200' '384 28800' '192 32400'; do
  read -r n start <<< "$spec"
  P=$(mktemp -d)
  echo "$P"
  flags=(--context "$n")
  if [ "$start" = 32400 ]; then flags+=(--repeat); fi
  python "$S/upstream.py" "$UP" "$P/native" --start "$start" --short-context "$n" --workers 4
  python "$S/short_panel.py" "$P" "$D" "${flags[@]}" > "$P/panel.json"
  python "$S/short_panel.py" "$P" "$D" "${flags[@]}" --audit | cmp "$P/panel.json" -
  python "$S/short_real.py" "$P" "$D" "$LAB_CACHE" "$CACHE" > "$P/real.json"
done
```

The first attempt at 192 used the previous seed for address selection and
the new seed for generation. Assembly rejected the incomplete strata. The
corrected run selected addresses with 36670, regenerated all 120 catalogue
draws and reused the unchanged independent upstream banks. The old ledger
now fails the schedule check. Tests cover multiple seed schedules and query
mutation at context 192. Retain all generation errors at their assigned slots.

## Separate reconstructed I2 classification witness

Run in a fresh directory. This uses the r0 reconstruction and original
1,024-row shape with 614 context rows. The timed operation includes the raw
draw and excludes probe fitting. Results include all attempts, with a
60-second wall limit per address. The original regression gate is unchanged.

```bash
C=$(mktemp -d)
python "$S/produce.py" reference "$C/i2" --start 1 --stride 3 --count 24 --workers 2
python "$S/i2_classifier.py" "$C" > "$C/summary.json"
```

[Classifier results](i2.json) record 24 attempts, 9 resource refusals,
15 scored, 12 accepted, two constant-target failures and one unpredictable
target. Three of 15 were weak before filtering. The median was 3.435 seconds
per attempt with concurrent CPU jobs. Small sample and contention limit
timing precision. These results do not meet the 0.75 s, 90% or 3% targets.
