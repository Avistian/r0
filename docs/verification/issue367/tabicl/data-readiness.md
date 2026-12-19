# Which data are ready for training?

Use the corrected [10,000-table draw](context-replay.md) for the next
architecture experiment. Its two seeds averaged .34911. The
[varied-context follow-up](context-training-results.md) averaged
.35374, below the .43225 released reference. Neither the unfinished
replacement bank nor the category pilot has a training result.

## New problems with the same mixture

The [sampling plan](scale-sampling.md) stops adding regression blocks
once each family has enough usable examples. These counts include
only the candidate regressions that reached measurement.

| Source | Measured | Passed |
|---|---:|---:|
| Unscheduled training surplus | 771 | 588 |
| History 110, 112, 114 | 1,008 | 794 |
| Nine-wide 111, 113 | 708 | 576 |
| Native 117 | 361 | 291 |
| Total | 2,848 | 2,249 |

The checks rejected 510 for insufficient distinct rows, 73 for affine
target recoding, 13 for width and three for target copies. Combining
the additional supply with eligible leftovers gave 881 useful History
examples out of 918 slots, 900/917 Nine-wide and 893/917 Native under
the family selection check. All three reached their stopping targets.
The remaining blocks were unnecessary.

The three binary generation partitions paused after 581, 507 and 544
completed positions. Their 16,505 completed proposals yielded 1,631
tables, including 799 imbalanced ones. One position exhausted its 128
attempts. The accepted files matched their recorded hashes and sizes.
The unfinished positions and their attempts are excluded from these
counts. **1,376 of 3,008 positions remain.** No new bank is eligible
from this partial evidence.

Complete all three partitions before running the [selection and
replay checks](scale-replay.md). Match 10,000 distinct replacements
across the same 51 cells, check every view, then bind the archive and
both seeds' schedules. The new launch path remains disabled without
those values. Only after passing these gates can the [four paired
runs](scale-plan.md) test new problems against replay. The separate
[nested support comparison](support-plan.md) is incomplete as well.

## Did longer contexts fix the category shortage?

Each extra pass used the same 10,000 tables with 7,197 categorical
tables and 37,464,320 categorical query cells. Count each table once
per pass with its own support. A pooled value occurred in that support
but did not receive one of its first 32 codes. A novel value never
occurred there.

| Pass and seed | Tables above 32 levels | Known pooled cells | Novel cells |
|---|---:|---:|---:|
| [Fixed 36701](context-catalog/exposure-v2-context-fixed-a.csv) | 317 | 22,140 | 5,901 |
| [Fixed 36702](context-catalog/exposure-v2-context-fixed-b.csv) | 318 | 22,061 | 6,073 |
| [Varied 36701](context-catalog/exposure-v2-context-varied-a.csv) | 331 | 22,595 | 3,903 |
| [Varied 36702](context-catalog/exposure-v2-context-varied-b.csv) | 336 | 22,655 | 3,814 |

Longer contexts reduced novelty. They left pooled cells near 0.06%,
well below the 2.73% seen in the original development inputs. The
[matched-size comparison](level-coverage.md) confirms the shortfall.
It also shows that 84% of the remaining skill gap belongs to datasets
without any explicit categorical feature above 32 observed levels.

## Separate generator smoke test

For the [category pilot](level-pilot-plan.md) we verified 325
historical ledgers and reserved all 3,016 binary slots, including
the eight preliminary positions. The [address record](context-catalog/level-addresses.json)
covers both the five separate smoke positions and the 96 planned
pairs. The latter have **not run**.

| Five smoke requests per policy | [Original](level-smoke/reference.csv) | [Expanded](level-smoke/expanded.csv) |
|---|---:|---:|
| Proposals | 13 | 17 |
| Accepted tables | 5 | 5 |
| Tables above 32 observed levels in any window | 0 | 3 |
| Questions with pooled or novel values out of 5,120 | 24 | 1,749 |
| Generation time, seconds | 30.34 | 175.47 |

One pair had identical requests and reproduced exactly. The other
four changed the requested category sizes. Generated graphs, labels,
column survival and retries can also change. The ten executions show
that the code can supply larger vocabularies. The timing warns that
doing so can be expensive. Five selected checks cannot establish an
effect size or a benefit to training. We excluded them from selection.

## Reproduce the checks

Use the [sampling environment](scale-sampling.md#offline-reproduction)
with ROOT pointing to the private identity directory. The first
command only needs the public counts. The remaining commands need the
original ledgers and approved upstream source. No command trains a
model. For the extra passes use the [exposure census](support-replay.md).

```bash
python -BP "$DOC/check_level_smoke.py"
"$VP" -s -BP "$DOC/level_addresses.py" --root "$ROOT" --out "$WORK/address.json"
cmp "$WORK/address.json" "$DOC/context-catalog/level-addresses.json"
"$VP" -s -BP "$DOC/level_pilot.py" --source "$SRC" --out "$WORK/levels" --smoke \
  | tee "$WORK/levels.log"
pin=$(awk '$1=="verified" {print $2}' "$WORK/levels.log")
"$VP" -s -BP "$DOC/level_counts.py" --folder "$WORK/levels" --digest "$pin" \
  --out "$WORK/counts" --smoke
```

Compare all columns except elapsed time. The ledger digest also
changes with runtime. The [audit](level_counts.py) checks the legal
stage and fields of each rejection against its request. It reopens
accepted tables and verifies all four windows. Refused payloads are
not retained, so their original measurements cannot be independently
recomputed from the log. The [paired analysis](level_results.py)
requires a complete pilot and rejects the smoke manifest.
