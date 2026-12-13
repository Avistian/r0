# Which public catalog entries have support?

These files contain 762 catalog memberships. CC18 is a subset of
OpenML, and the other catalogs can overlap. The rows are metadata
checks, not a count of distinct training datasets. No real labels
participate in these checks.

Each profile column counts successful matches across 32 references
and 100 seeded subsamples per reference. Divide by 3,200 for a rate.
A match requires at least five accepted examples in the same cell in
a size-matched sample. Each reference reuses its inventory and the
same real catalog. The 3,200 checks are dependent.

| Catalog | Entries | Always | Sometimes | Never |
| --- | ---: | ---: | ---: | ---: |
| [TabArena classification](TabArena-classification-1.csv) | 38 | 27 | 5 | 6 |
| [TabArena regression](TabArena-regression-1.csv) | 13 | 11 | 0 | 2 |
| [CC18 classification](CC18-classification-1.csv) | 72 | 41 | 8 | 23 |
| OpenML classification [1](OpenML-classification-1.csv) · [2](OpenML-classification-2.csv) · [3](OpenML-classification-3.csv) | 394 | 222 | 50 | 122 |
| [OpenML regression](OpenML-regression-1.csv) | 103 | 75 | 0 | 28 |
| [BeyondArena classification](BeyondArena-classification-1.csv) | 98 | 30 | 8 | 60 |
| [BeyondArena regression](BeyondArena-regression-1.csv) | 44 | 20 | 0 | 24 |

Counts above refer to the revised split, labeled primary. Nine is the
original nine-wide rule, control is candidate 6 and native is the
upstream baseline. On TabArena, IDs 46962, 46969 and 46916 share
a wide binary cell. Each gained 2,423 matches from zero. Two other
classification entries lost four matches each. TabArena regression
was unchanged. The gains do not show that the full feature or outcome
distribution is represented.

Width bands 0–8 have inclusive upper bounds 4, 8, 16, 32, 64, 128,
256, 512 and infinity. For TabArena, criterion gives the exact class
count or zero for regression. For the other catalogs it gives the
missing-value fraction band with inclusive upper bounds 0, 0.01,
0.05, 0.20 and 1. OpenML and TabArena use dataset IDs. BeyondArena
uses dataset names. Each group, task, profile and reference must
reconcile exactly to the original aggregate before export.

With the [paired replay inputs](../../paired.md), run

```bash
python "$S/paired_catalog.py" "$O" "$W" "$O/paired-catalog" "${audit_inputs[@]}"
```
