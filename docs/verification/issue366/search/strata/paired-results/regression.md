# Where did hard regression go?

**Most of the loss occurs when replacing targets.** Among 5,760
ordinary regression proposals, 1,296 scored below 0.15 with the
original response. Only 45 were below 0.15 after routing. The filter
removed 18 more and final selection left 19. The 144 supplemental
regression deliveries contributed zero additional hard tasks.

| Ordinary inputs | Original hard | After routing | Accepted hard | Delivered hard |
| --- | ---: | ---: | ---: | ---: |
| 3,920 unchanged | 35 | 35 | 19 | 15 |
| 1,840 rewritten | 1,261 | 10 | 8 | 4 |
| All 5,760 | 1,296 | 45 | 27 | 19 |
| First 50 per block, a subset | 192 | 5 | 2 | 1 |

The first 50 ordinary regression addresses of block 48 alone had
12 hard original responses. None remained hard after substitution.
See the [block counts](regression.csv) including all 16 such slices.
The full delivery rate was 19/5,664 or 0.34%. Hardness here measures
low GBDT lift against the context mean on query rows. It can reflect
noise. These counts do not measure transfer or instructional value.

## Matched comparison

The recipe keeps the 245 highest context-only ExtraTrees regression
scores of 360 ordinary addresses per block and replaces the other
115 responses. This intentionally concentrates low original scores
in the rewritten group. Re-evaluating the original target on the same
inputs isolates the observed change on those addresses. Of 1,261 hard
originals routed to other mechanisms, nine stayed hard. One originally
easier task became hard. The comparison uses the unfiltered original
as a diagnostic, so 1,296 is not a native delivery count.

The audit checks raw source hashes, unchanged identities and GBDT scores,
then reconciles delivered counts including supplements to the saved
inventory reports. Query scores never enter routing or selection.

```bash
python "$S/paired_regression.py" "$O" "$O/paired-regression" --workers 8
```

Keep the evaluated split frozen. A future challenger could preserve some
lower context-score graph responses and test whether a second probe can
learn them. It would need new inventories and the same coverage gates.
