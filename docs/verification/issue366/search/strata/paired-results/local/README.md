# Feature coverage on 25 cached tables

**The broader comparison leaves the production decision open.** The revised
split averaged 0.283 more classification matches and 0.275 more regression
matches than native. Both descriptive intervals include zero. Candidate 6
retains a classification advantage at twice the proposal budget.

[Original CPU decision](../README.md) · [Frozen recipe](../recipe.json) ·
[Summary](summary.csv) · [Paired differences](differences.csv) ·
[Per-reference counts](panels.csv) · [Source hashes](sources.json)

## Expected matching tables

| Panel | Tables | Revised split | Nine-wide | Candidate 6 | Native |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original classification | 17 | 10.864 | 10.861 | 11.336 | 10.577 |
| Added classification | 3 | 1.372 | 1.376 | 1.290 | 1.375 |
| Combined classification | 20 | 12.236 | 12.237 | 12.626 | 11.953 |
| Original regression | 3 | 1.102 | 1.073 | 0.934 | 0.890 |
| Added regression | 2 | 1.178 | 1.173 | 1.324 | 1.115 |
| Combined regression | 5 | 2.280 | 2.245 | 2.258 | 2.005 |

The revised split beat native in eight of 16 inventories on combined
classification and 11 of 16 on combined regression. Intervals were
−0.113 to +0.711 and −0.043 to +0.595 respectively. The earlier, narrower
regression interval excluded zero. The extension adds two regression
tables and shows greater variability across inventories. On the additions
alone, the differences were −0.003 classification and +0.063 regression.
These feature matches cannot establish predictive accuracy.

## New tables and one separate stress test

Each [count](tables.csv) is out of 3,200 comparisons per table and
profile. [Per-reference rows](hits.csv) count hits out of 100.
The CSV columns primary, nine and control refer to the revised split,
nine-wide and Candidate 6.

| Source | Rows | Width | Revised split | Nine-wide | Candidate 6 | Native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chess positions, OpenML 3 | 3,196 | 36 | 2,739 | 2,726 | 2,616 | 2,473 |
| Titanic, OpenML 40945 | 1,309 | 7 | 10 | 10 | 3 | 0 |
| Optical digits | 1,797 | 64 | 1,641 | 1,666 | 1,509 | 1,928 |
| Gapminder | 1,704 | 7 | 2,416 | 2,399 | 2,792 | 2,429 |
| Birmingham parking | 35,717 | 3 | 1,353 | 1,353 | 1,445 | 1,139 |
| ogbn-arxiv, separate stress | 90,941 | 128 | 0 | 0 | 0 | 0 |

- The two OpenML files are the local scikit-learn package copies. Chess
  excludes class. Titanic uses passenger class, sex, age, sibsp, parch,
  fare and embarkation. Exclude survival, boat, body and free text.
- The scikit-learn optical digits subset uses all 64 pixel columns,
  excluding the digit. It is the UCI test subset, so it cannot stand
  for a full OpenML feature audit.
- Plotly Gapminder excludes life expectancy and duplicate ISO codes.
  It retains country, continent, year, population, GDP per capita and
  both centroid coordinates. Birmingham parking excludes occupancy and
  uses site, capacity and a numeric timestamp. Both are feature views
  for regression diagnostics. Repeated sites and countries and random
  contexts are unsuitable for inferring forecasting performance.
- The 128-column paper embeddings use only official ogbn-arxiv training
  indices. No labels or graph structure entered the diagnostic. This
  40-class graph task is outside the recipe's task envelope. Its
  feature-only stress result stays outside the 25-table summary.

The extension uses five additional origins. It excludes further copies
of the original tables, small tables with fewer than 614 rows and
non-feature results files. A catalog entry can overlap a feature table.
Do not add this count to [metadata coverage](../catalog/README.md).
Full CC18 and TabArena feature audits remain unmeasured.

## Method and replay

The comparison pins the original recipe and source index, checks all
48 proposal ledgers and retains the 20-table results by reference.
It verifies those scores against the committed panel summaries before
adding new hits. No real data enter proposal ranking or training.

For each of 100 seeds from 366 to 465, draw 614 rows without replacement
per table and rank nominal levels within that context. Use the same
eight descriptors and equal-sized accepted pools as the original audit.
Each query matches when a synthetic neighbor lies within its nearest
anchor's third-neighbor radius. The two references per inventory share a
synthetic inventory. Average their differences first, then resample the
16 paired inventories 20,000 times with seed 38471 and take the 2.5% and
97.5% quantiles. This holds tables fixed and excludes uncertainty from
new benchmarks or earlier search.

After the [paired replay](../../paired.md), set SK to the local
scikit-learn package's datasets directory, PL to Plotly's
package_data/datasets directory, and LAB to the local lab data root
containing cache/l068-release and l112/official. Use only the existing
pinned files and a fresh output directory. No installation or download
is part of this check.

```bash
python "$S/local_panel.py" "$O" "$W" "$SK" "$PL" "$LAB" "$O/local25-context"
python "$S/local_recount.py" "$O" "$W" "$SK" "$PL" "$LAB" "$O/local25-context"
```

The [independent recount](recount.csv) reconstructs delivery membership
from selected identities and uses dense pairwise distances to check
every new table, profile and reference against the tree-based scorer.
