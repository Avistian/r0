# What does 35% mean to the two predictors?

Give the class the overall recipe and ask this first. If you draw a
regression problem in the search challenger, how often does it come
from a new graph?

The [search](matched-search.md) set a budget of 3,500 new graphs for
10,000 tables. It reserved 2,950 of those graphs for binary tasks. The
older sources could supply many multiclass and regression problems but
relatively few distinct [eligible binary tasks](matched-inputs.md).
That choice couples the source and the task. The following counts are
the actual **physical tables** in the search challenger, for either seed.

| Source | Binary | Multiclass | Regression | All |
|---|---:|---:|---:|---:|
| New graphs including supplements | 2,950 | 275 | 275 | 3,500 |
| Native | 115 | 914 | 917 | 1,946 |
| History | 115 | 920 | 918 | 1,953 |
| Nine-wide | 115 | 920 | 917 | 1,952 |
| Equal-weight | 39 | 304 | 306 | 649 |
| **Total** | **3,334** | **3,333** | **3,333** | **10,000** |

The answer for regression is 275 / 3,333 = **8.25%**. The answer for
binary is 2,950 / 3,334 = **88.48%**. Every table appears four times
with disjoint rows, so the percentages also hold for the 40,000 table
views. If you generate 35% of each task from new graphs, you create a
different training population even with the same overall percentages.

## How much training did one model see?

The 12 primary runs total 120,000 updates. No single predictor received
all of that training. One seed ran for 10,000 updates of four table
views. In the chosen recipe, 26,668 views trained the classifier and
13,332 trained the regressor. Each view supplied 768 labeled rows and
256 queries. That makes 10,240,000 supervised query positions across
the two predictors. The four views of any one table share a generator
draw even though they use disjoint rows.

For perspective, [TabICLv2 §4.1](https://arxiv.org/html/2602.11139v1#S4.SS1)
reports 500,000 first-stage updates of 64 datasets, each with 1,024
rows. That is 32 million dataset presentations, **800 times** the
40,000 views in one of our runs. This ratio counts presentations only.
It cannot predict relative training time, effective data diversity
or how much performance another 10,000 updates would buy.

The paper's [stage comparison](https://arxiv.org/html/2602.11139v1#A2.SS1)
also illustrates why row count matters. On TALENT datasets over 10,000
rows, mean rank improved from 14.91 to 5.50 to 4.71 as the authors added
stages with larger tables. Lower rank is better. Our development metric
uses a different dataset panel and scale. The next comparison should
test longer contexts separately, holding the data recipe fixed.

## Trace update 4 of the challenger

Look up the fourth line of data in `batches.csv`, column `search-a`.
Each pair of letters encodes one table. G, N, H, T and E stand for the
five source rows above. B, M and R stand for the three task columns.
The value `HMGBGRGB` is the following batch.

| Position | Source | Task | Classifier coefficient | Regressor coefficient |
|---|---|---|---:|---:|
| 1 | History | Multiclass | 1/3 | 0 |
| 2 | New graphs | Binary | 1/3 | 0 |
| 3 | New graphs | Regression | 0 | 1 |
| 4 | New graphs | Binary | 1/3 | 0 |

Binary and multiclass tables use the same classification model. Its
objective for this update is the mean of three cross-entropy losses.
Regression uses a separate model. Its objective is the pinball loss
from position 3, averaged over queries and quantile levels. One model
can be idle when all four tables train the other model. Subdividing a
batch to fit GPU memory keeps the full task divisor in
[the training code](../../../../scripts/mixture367/tabicl_batches.py).

New graphs supply three of four views in that update. They receive
two thirds of the classifier's loss weight and all of the regressor's.
Now exchange the sources of two binary tasks in different batches.
Even with unchanged source and task counts, one batch could give the
binary table a weight of 1 and the other a weight of 1/3.

## Count the whole schedule

For each table, add 1 divided by the number of tables training its
predictor in that update. Divide the source sum by the count of updates
in which the predictor participates. The [reader](course_coefficients.py)
uses twelfths so all four possible divisors give exact integers. For
example, seed A of the challenger gives the new graphs 57,384 twelfths
over 9,873 classification updates, or 48.435% of the weight.

| New graph share | All tables | Binary | Multiclass | Regression | Classifier weights A / B | Regressor weights A / B |
|---|---:|---:|---:|---:|---:|---:|
| Three fixed substitutions | 50% | 91.002% | 29.493% | 29.493% | 60.029 / 60.303% | 29.625 / 29.564% |
| Search challenger | 35% | 88.482% | 8.251% | 8.251% | 48.435 / 48.413% | 8.222 / 8.074% |

These are shares of the coefficients multiplying per-table losses
before gradient clipping. Gradients can differ greatly in size and
direction. Learning rates, clipping, momentum and the optimizer all
affect the resulting parameter changes. A coefficient share cannot
give a source credit for that share of a model's performance.

The three fixed substitutions preserve the graph positions. Going
from those recipes to the challenger removes 1,500 graph slots in
total. Only 84 of the reduction comes from the binary count. The other
1,416 come equally from multiclass and regression. A difference in
binary performance can still reflect which graphs were selected,
their difficulty, a change in the other sources or the multiclass
examples seen by the same classifier.

## Recalculate all 12 schedules

In the instructor pack, run these commands from `practice` with
Python 3.11 or later. No dependencies or training examples are needed.
The CSV contains the source and task codes at 10,000 positions in
each run. A position here means a four-table optimizer update. A and
B use seeds 36701 and 36702. Names `10000`, `typed`, `blend`, `more`,
`pair` and `search` mean the original, graph-only, matched equal,
Native-heavy, History plus Nine-wide and challenger runs.

```sh
sha=e5f55c62d7d8a3afbacdf9800848c96ba298aa5752dbc7853d07edea80541335
python -I course_coefficients.py batches.csv --sha256 "$sha" --out replay.json
python -I course_coefficients.py batches.csv --sha256 "$sha" --source H
cmp coefficients.json replay.json
```

Repeat with `--source E`. Why does the original control give that
source a different share of the classifier and regressor weights
despite sampling exactly 2,500 tables from every older source?

The [aggregate file](coefficients.json) contains all counts. The
[extraction script](training_codes.py) checks the source inventory,
ordered schedules, physical table counts, effective task counts and
participation of each predictor against the run audits. All corrected
recipes must have the same task at every position for each seed. The
older control uses its actual two-class support to identify binary
problems originally marked multiclass.

A second check used the trainer's
[batch selection](../../../../scripts/mixture367/tabicl_specialists.py)
directly on the saved schedules. It recovered all 480,000 codes, the
divisors for 120,000 updates and the task counts in 240 intervals of
500 updates. This verifies the schedules. The separate checkpoint
histories establish which updates completed.

To rebuild the CSV in the research checkout, set `OUT` to the identity
results directory and `DOC` to this verification directory. Leave the
checked local source inventory, published indexes and schedules in place.

```sh
python "$DOC/training_codes.py" --root "$OUT" --out batches.csv
```

## Could we use 35% graphs in every task?

Even this alternative needs new data. The four older source banks
contain 18,075 distinct admitted tasks after assigning each shared
problem to one bank. Only 1,513 are binary. Just 176 of those have at
most 612 minority labels in their 3,072 labeled rows. Optional masks
change the observation of a source without creating a new problem.

| Older bank | Binary available | Imbalanced binary | With imbalance and a categorical feature | Binary needed for the alternative | Shortfall |
|---|---:|---:|---:|---:|---:|
| Native | 343 | 85 | 58 | 650 | 307 |
| History | 545 | 37 | 23 | 650 | 105 |
| Nine-wide | 418 | 42 | 23 | 650 | 232 |
| Equal-weight | 207 | 12 | 8 | 217 | 10 |
| **Total** | **1,513** | **176** | **112** | **2,167** | **654** |

For the original target of 3,334 binary problems, at least
3,334 − 1,513 = **1,821** must come from new graphs if we only use
these banks. The search deliberately required 2,950. That higher
quota and the preference for imbalanced tasks are design choices.

At a uniform 35%, the nearest binary allocation would instead be
1,167 new graphs. Divide the other 2,167 by the challenger's nominal
30/30/30/10 ratios using largest remainders. The shortfalls above are
minimum counts of **additional admitted, distinct** binary problems.
Keeping the challenger's 1,726 imbalanced cases would require at least
1,726 − 1,167 − 176 = **383** more imbalanced problems among the older
families, even if every binary graph were imbalanced. Those 383 could
be part of the 654. Rejection, deduplication and additional selection
criteria can increase the number of proposals needed.

For a new experiment, generate enough candidates in the short cells
and screen them first. Match the task counts, class balance, width and
difficulty as closely as possible before varying the source mix within
each task. Keep the current paired result as a comparison of complete
recipes. It cannot isolate a single generator's effect.

### Verify the available counts

In the research checkout, put `scripts/mixture366`, `scripts/mixture367`,
`scripts`, `src` and this directory on `PYTHONPATH`. Point `S1` at the
earlier four pools and `OUT` at the identity results directory. This
reads the original publications and their probe and trimming receipts.

```python
from collections import Counter, defaultdict
from pathlib import Path
import hashlib, json, os
import matched_supply as supply

root, pool = (Path(os.environ[k]) for k in ("OUT", "S1"))
raw = (root / "frozen/sealed.json").read_bytes()
assert (
    hashlib.sha256(raw).hexdigest()
    == "85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611"
)
proof = json.loads(raw)["inputs"]
candidates = defaultdict(list)
for arm in ("native", "history", "nine-wide", "equal-weight"):
    receipt, rows = supply.load_arm(root, pool, arm)
    assert receipt == proof["inputs"][arm]
    for row in rows:
        candidates[row.base.key].append(row.base)
assert len(candidates) == 18075
counts = defaultdict(Counter)
for key, group in candidates.items():
    owner = supply.owner(key, [item.arm for item in group])
    row = next(item for item in group if item.arm == owner)
    counts[owner]["total"] += 1
    if row.k == 2:
        counts[owner]["binary"] += 1
        counts[owner]["imbalanced"] += int(row.imbalanced)
        counts[owner]["both"] += int(row.imbalanced and row.typed)
for arm, values in sorted(counts.items()):
    assert values["total"] == proof["owned"][arm]
    print(arm, values)
```
