# Do numerical targets behave like continuous measurements?

A binary classification task contributes to the classification loss.
A numerical target with two distinct values contributes only to the
regression loss. That distinction matters for this generator. Counting
unique target values alone would overstate the classifier's exposure to
binary tasks.

The [original control audit](target-support.json) counts exact FP32
values in the labeled rows of each regression input. For development
data we show every original context and the first 768-row window on
each dataset with 3,072 labels, using the same partition as
the [context study](feature-use.md). The real examples have different
target scales and measurement precision.

| Labeled inputs | Examples | Median distinct values | Exactly two | Ten or fewer |
|---|---:|---:|---:|---:|
| Original A · 3,072 rows | 3,680 | 3,063 | 38 | 247 |
| Original B · 3,072 rows | 3,645 | 3,063 | 33 | 245 |
| Original A · 768 rows | 14,720 | 767 | 158 | 1,003 |
| Original B · 768 rows | 14,580 | 767 | 139 | 1,004 |
| First graph pilot · 768 rows | 512 | 161.5 | 45 | 119 |
| Revised graph pilot · 768 rows | 512 | 268.5 | 35 | 99 |
| Real development · full | 12 | 846.5 | 0 | 1 |
| Real development · 768 rows | 7 | 509 | 0 | 1 |

The revised pilot removed [graphs with repeated inputs](graph-diversity.md).
The share of regression windows with at most ten target values fell
from 23.2% to 19.3%. It was 6.8% in the original two runs combined.
The revised draw still supplies many numerical targets concentrated on
a few discrete levels. This is a distribution difference. Repeated or
rounded target measurements can be legitimate regression problems.

Conversion to FP32 reduced the number of distinct targets on 661 of
the original 29,300 regression windows. No window went from more than
two distinct values to two during that conversion. On the [first](graph-limits-fresh.json)
and [revised](graph-limits-extended-1.json) pilots, counting distinct
values again after packing the labeled targets reproduced every count
in the last two columns. No window had a constant context. Neither
audit changes the task, loss or sample membership.

On the [full training draw](graph-limits-10000.json), 232 of 3,333
regressions have just two distinct targets among the 3,072 labels.
Of 13,332 windows, 1,012 (7.59%) have two and 2,284 (17.13%) have
at most ten. No window is constant. The largest query deviation is
2,882.54 standard deviations, using the corresponding context for
normalization. Eleven of 3,412,992 queries exceed 100. All are finite.
Report this tail separately. Choosing tasks by their query labels
would compromise the comparison.

## Reproduce locally

The [counting script](target_support.py) checks the source schedules
and compares the input counts with the [task audit](task-inputs.md).
It does not use query labels. The [numerical audit](graph_limits.py)
also checks the query range and packing on the pilot and training
populations. Use the same offline paths as the [graph study](graph-training.md).

```bash
python "$doc/target_support.py" --root "$OUT" --pool "$S1" \
  --tables "$TABLES" --reference "$BASE/reference.json" --out "$OUT/target-support.json"
for draw in fresh extended-1
do
  python "$doc/graph_limits.py" --root "$OUT/graph-$draw" \
    --values "$OUT/graph-values-$draw.json" --out "$OUT/graph-limits-$draw.json"
done
```
