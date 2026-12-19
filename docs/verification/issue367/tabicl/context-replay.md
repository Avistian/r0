# Does the same recipe win after we change the random seeds?

**Yes on the synthetic search.** The same recipe led both draws and
qualified for the training repeat. This checks how a policy selects
from the same source bank. A high synthetic score measures coverage.
It cannot tell us whether the trained model predicts real outcomes.
The [training repeat](#did-the-selected-recipe-survive-the-corrected-draw)
showed a gain over the original control with both seeds. Use the
[corrected training schedules](#which-training-files-should-the-next-model-use)
for the next architecture comparison.

## Why repeat the draw?

Consider two versions of an invented table. Keep its 3,072 labeled rows
identical. Change an answer on one of the 1,024 reserved query rows.
If you hash the whole table, even a one-bit change can produce a new
seed. A difficulty probe still sees only labeled examples, but it may
now fit on a different subset of them. A table near a cutoff might
enter or leave the selected population.

The first search had this indirect dependency. We found no evidence
of a preferred label or direction. It still fell short of the
[planned independence requirement](matched-plan.md). We kept its
ranking and measurements as exploratory evidence. Real evaluation
data played no role in either synthetic draw.

For the [follow-up](context-replication-plan.md), we derived the seed
from the labeled feature matrix and targets, shape, categorical column
count and class count. The [driver](context_draw.py) normalizes signed
zero and missing values before hashing. We used the new key for
difficulty splits, masks, priority, ties and assignment of shared
sources. Full hashes remain useful for checking files and joining
two presentations of the same original graph. We left the parent
bank, upstream admission, discovery panels, score and 72 candidate
policies fixed. We did not regenerate the parents.

## What moved?

Both searches admitted all 72 designs. The top five kept the same
members. The last two traded places. Across all 2,556 pairs, **61**
reversed order (2.39%). The mean absolute change in synthetic score
was .001190.

| Recipe | First rank | First score | Second rank | Second score |
|---|---:|---:|---:|---:|
| `g35-native-b1-h0-m6` | 1 | .756719 | 1 | .757950 |
| `g35-native-b1-h1-m6` | 2 | .753498 | 2 | .752867 |
| `g50-native-b1-h0-m6` | 3 | .748976 | 3 | .746417 |
| `g35-native-b1-h0-m28` | 5 | .743754 | 4 | .744912 |
| `g35-native-b0-h0-m6` | 4 | .744857 | 5 | .744490 |

The top two here are variations of a coverage policy. Only the first
went into the six-way transfer experiment. Native-heavy, the runner-up
on the development panel, is a separate fixed mix. Equal weighting of
the five coverage components also selected the first recipe. Dropping
breadth changed the second selection to `g35-native-b0-h0-m6`.
Dropping any of the other components one at a time kept the leader.

## How can the leader stay the same if the data change?

Recipe parameters constrain counts and selection criteria. They do
not specify a unique list of files. The bank contains 32,678 records
for 29,833 distinct physical sources. Each of the 2,845 sources shared
by History and Nine-wide needs one owner. Under the second key 701
switched from History to Nine-wide and 741 went the other way.
No distinct physical sources shared a context key. The corrected draw
produced 6,464 eligible masked alternatives.
Only 404 of those appear in the training repeat.

| Policy | Shared sources | Identical files | Identical file at same index |
|---|---:|---:|---:|
| Matched equal | 6,282 | 5,140 | 1,631 |
| Native-heavy | 6,533 | 5,391 | 1,635 |
| History + Nine-wide | 7,111 | 5,606 | 1,633 |
| First search policy | 6,654 | 5,959 | 1,668 |

Each row compares two populations of 10,000 tables. The last column
counts positions in the physical index, before applying a training
seed's schedule. A shared source can produce a different file after
switching its presentation or missingness. Of 695 shared sources with
different files in the chosen recipe, 252 switched between History
and Nine-wide. The remaining 443 kept their source family.

| Task | Tables in each draw | Same source and task | Identical file | Same file and position |
|---|---:|---:|---:|---:|
| Binary | 3,334 | 2,839 | 2,593 | 1,606 |
| Multiclass | 3,333 | 1,562 | 1,391 | 35 |
| Regression | 3,333 | 2,250 | 1,975 | 27 |

Three shared sources changed classification type when their presentation
changed. Two became binary and one became multiclass. That accounts for
the difference between the 6,651 same-task sources here and 6,654 in
the previous table. The class count at each position stayed the same.
In particular, both draws put 2,950 binary, 275 multiclass and 275
regression problems in the graph allocation.

## Which numbers should we reproduce?

For the same 10,000-table scale, generate **3,500 graph tables** and
select **1,946 Native, 1,953 History, 1,952 Nine-wide and 649 Equal-weight**.
Use the following source-by-task counts as constraints. The six percent
setting controls added masks. It does not force the percentage of
tables containing missing values to be six.

| Source | Binary | Multiclass | Regression |
|---|---:|---:|---:|
| Graphs | 2,950 | 275 | 275 |
| Native | 115 | 914 | 917 |
| History | 115 | 920 | 918 |
| Nine-wide | 115 | 920 | 917 |
| Equal-weight | 39 | 304 | 306 |

| Property of a training table | First | Second |
|---|---:|---:|
| From the initial graph bank | 2,168 | 2,171 |
| From additional mixed graphs | 265 | 273 |
| From additional rare binary graphs | 683 | 681 |
| From additional wide graphs | 384 | 375 |
| At least one categorical feature | 7,163 | 7,197 |
| Imbalanced binary | 1,726 | 1,717 |
| More than 64 columns | 854 | 861 |
| Missing values | 1,098 | 1,115 |
| Added mask | 381 | 404 |

The first four rows partition the graph allocation. The other properties
overlap. The original source proportions alone cannot reproduce the
difficulty, width and class balance or the order in which the two
specialists received updates.

## Did a fresh pass reproduce the selection inputs?

Yes. We ran the same pinned measurement code twice from empty
directories, starting each source at its first table. We compared
every record and every receipt directly, then read each pair of
masked files and compared the full bytes. No result from a partial
measurement cache was needed.

| Source | Measured presentations per pass | Masked alternatives per pass |
|---|---:|---:|
| Native | 4,474 | 0 |
| History | 6,441 | 1,816 |
| Nine-wide | 6,482 | 1,866 |
| Equal-weight | 3,523 | 0 |
| Initial graphs | 9,999 | 2,782 |
| Additional mixed graphs | 480 | 0 |
| Rare binary graphs | 767 | 0 |
| Wide graphs | 512 | 0 |
| **Total** | **32,678** | **6,464** |

All 32,678 presentation records and 6,464 alternate files agreed
byte for byte. The [comparison receipt](context-catalog/context-reproduced.json)
records the two passes, the program and replay hashes, and the digest
of each source's measurements and sorted file manifest. Its SHA-256 is
`391cfeec7329ff9ae4b7c2178b3a4da7013dd57f3ebed9c628d1660c92ceb0b6`.

A masked alternative is an additional version that the search can
choose. It does not increase the number of source graphs. Running the
same deterministic procedure twice checks reproducibility. It supplies
no additional independent evidence about transfer to real data.

## Did the selected recipe survive the corrected draw?

**Both seeds beat their matching control.** The rule also required that no
task lose more than 0.02 in mean skill. The largest drop was 0.00141 on
regression.

| Context-only draw | Mean | Seed 36701 | Seed 36702 | Binary | Multiclass | Regression | 95% interval |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5,000 updates | 0.32838 | 0.33032 | 0.32644 | 0.16176 | 0.50523 | 0.31816 | [0.26101, 0.39560] |
| 10,000 updates | 0.34911 | 0.35276 | 0.34546 | 0.17003 | 0.53201 | 0.34529 | [0.27978, 0.41924] |
| Final minus original control | +0.00610 | +0.00995 | +0.00224 | +0.00879 | +0.01091 | −0.00141 | [+0.00018, +0.01147] |
| Final minus first draw | −0.00043 | +0.00227 | −0.00312 | +0.00007 | −0.00287 | +0.00152 | [−0.00372, +0.00311] |

The last two rows compare corresponding 10,000-update runs. Each interval
uses 10,000 paired resamples of datasets within tasks. Both seeds travel
with each dataset. These follow-up intervals are descriptive. They do not
measure variation across new training banks.

The [checkpoint comparison](context-trajectory.md) pairs each model
with its own 5,000-update checkpoint. Both seeds improved on the same
34 development datasets between 5,000 and 10,000 updates.

| Task | Change vs control | 95% interval | Change vs first draw | 95% interval |
|---|---:|---:|---:|---:|
| Binary | +0.00879 | [+0.00476, +0.01318] | +0.00007 | [−0.00209, +0.00218] |
| Multiclass | +0.01091 | [−0.00318, +0.02390] | −0.00287 | [−0.01149, +0.00669] |
| Regression | −0.00141 | [−0.01221, +0.00569] | +0.00152 | [−0.00295, +0.00585] |

The corrected draw beat the original control on 37 and 33 of the 48
datasets for seeds 36701 and 36702 respectively. It improved on both seeds
on 25 datasets. A gain in the task-balanced score need not coincide with a
majority of dataset wins.

The interval comparing the two draws includes zero. We cannot resolve a
difference between them on this panel.

The original six-way ranking stays fixed. Use the corrected draw for a
provisional architecture experiment and keep Native-heavy as the
alternative. This second draw does not rank the other five recipes under
the new selection procedure.

### What does the average hide?

| Diagnostic | Original control | First draw | Corrected draw | Released TabICLv2 | Preferred |
|---|---:|---:|---:|---:|---|
| Binary AUC | 0.80113 | 0.80704 | 0.80998 | 0.83779 | Higher |
| Binary balanced accuracy | 0.64152 | 0.64518 | 0.64283 | 0.69274 | Higher |
| Binary Brier score | 0.20303 | 0.19980 | 0.19961 | 0.17802 | Lower |
| Minority recall on imbalanced tasks | 0.15979 | 0.15832 | 0.15185 | 0.27806 | Higher |
| Other-class recall on imbalanced tasks | 0.99026 | 0.98977 | 0.99143 | 0.98622 | Higher |
| Multiclass accuracy | 0.87583 | 0.87721 | 0.87791 | 0.90884 | Higher |
| Multiclass log loss | 0.33770 | 0.32489 | 0.32712 | 0.26571 | Lower |
| Normalized regression RMSE | 0.51157 | 0.51344 | 0.51139 | 0.42106 | Lower |
| Central 90% coverage | 0.91089 | 0.92314 | 0.91817 | 0.90328 | Near 0.90 |
| Normalized interval width | 1.59684 | 1.63519 | 1.60913 | 1.16138 | At comparable coverage |

Each metric gives equal weight to datasets within its group. The two recall
rows use the 16 binary datasets with a class below 20% in the labeled
examples. The more likely class wins each prediction. No thresholds were
fitted on queries. Compare the two recall rows together. In regression,
check both coverage and interval width. Predicting a very wide interval can
achieve high coverage without a useful range.

Here RMSE and interval width are divided by the query target standard
deviation for each dataset. This calculation happens only during
evaluation. These diagnostics do not enter the ranking.

On the 16 imbalanced binary datasets, the corrected draw found about 15 of
every 100 minority examples on average, compared with about 16 for the
control and 28 for released TabICLv2. The better overall score still leaves
this weakness. A [follow-up using only labeled rows to choose each cutoff](context-cutoffs.md)
targeted a 1% false-positive rate. The corrected draw found 14.75% of
minority examples and released TabICLv2 found 27.83%. The achieved
false-positive rates were 0.80% and 1.07%, respectively.

### Which training files should the next model use?

Use the **`search-repeat`** population and the
[paired schedules](paired-stream.md) for seeds 36701 and 36702. Check the
[input archive and index](../../../../scripts/mixture367/search-repeat-pins.json)
before training. The [selection record](context-catalog/selection.json)
separates 273 mixed and 375 wide graph tables. The training records group
these 648 under `supplement`. Both counts describe the same inputs.

| Seed | Updates containing classification | Updates containing regression | All updates |
|---|---:|---:|---:|
| 36701 | 9,873 | 8,058 | 10,000 |
| 36702 | 9,880 | 8,058 | 10,000 |

A batch of four tables can train both predictors. Preserve which tables
share each update, along with their row windows and class orders. For the
next architecture, check the per-seed schedule hashes, record an evaluation
before any update and measure elapsed time and peak memory as well as
skill.

### Verify the second draw

The [plan](context-replication-plan.md) fixed the test for a repeated
direction. We trained the selected policy again on seed
[36701](paper-v2-search-repeat-a-learning-10000.json) and
[36702](paper-v2-search-repeat-b-learning-10000.json). The untrained
measurements matched the corresponding first-draw runs exactly. Each seed
reached 10,000 updates with 40,000 training views. The CPU replay checked
the 5,000- and 10,000-update checkpoints for each seed. The final pair
passed the synthetic checks against a linear model, five nearest neighbors
and shuffled labels.

Read the [measured comparison](context-catalog/repeat-results.json), the
[anonymous repeat errors](context-catalog/repeat-errors.csv) and the
[first error matrix](outcomes/errors.csv). The
[reproduction guide](reproduce-outcome.md) checks the predictions against
the original queries. The [course instructions](teaching.md) reproduce the
ranking and contrasts from these aggregate files. The
[predictor check](predictor-replay.md) covers both model archives.

Repeat report SHA-256 `4ac4d32e8554bc2c87f322df720266a39dc73f650b34ee7c6ea56d58a7b44be2`.

Repeat errors SHA-256 `95fd4b2684634b66c114b24b06927a5e02d029319ef0ef48a7a5f1ede80dea51`.

## Audit trail

- The [first grid](recipe-catalog/) and [second grid](context-catalog/)
  contain all 72 entries apiece. Join the parts in the order specified by
  [the catalog reader](matched_catalog.py). The [comparison](context-catalog/comparison.json)
  records reversals and changes in the component weights.
- The [context receipt](context-catalog/context-replay.json) has SHA-256
  `015f469fc80a6faf420fac70d8de272277eb6e64ae3dda25df0866d51894e361`.
  Each of the eight successful measurements started at the first table.
  An earlier attempt to start the additional mixed draw failed writing
  the header before processing any tables.
- The [recount](context-catalog/recount.json) checks ownership
  from the two context hashes of each shared graph and checks overlaps
  directly in the physical indices. The [archive guide](archive-pins.md)
  gives the historical revision and reconstruction steps.
- The [independent reader](course_repeat.py) checks policy scores
  and ranks. The repeat keeps the [first decision](matched-results.md)
  fixed. Discovering this issue after seeing some development scores
  makes the second experiment a sensitivity check on a used panel.
