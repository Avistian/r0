# What happened when we trained only on the new graphs?

**The transformer learned, but replacing the entire source mix lost
.01127 in mean development skill.** The loss appeared on both seeds.
Binary skill improved slightly. Multiclass and regression both fell.
The overall result does not justify replacing the earlier four-source
control with the graph-only draw.

We first [fixed all four mixed draws](matched-selection.md), then
opened the results of the two graph-only runs. The following comparison
uses the [prespecified metric and wider intervals](matched-plan.md).
It does not select a best mixture among conditions still to be compared.

## What reached the model

The [graph experiment](graph-probe.md) used the same two task models,
initial weights per seed, optimizer and update count as the
[existing control](window-results.md). Each seed used the same 10,000
new graphs. Four disjoint row windows per graph resulted in 40,000
table presentations. Of these, 13,336 were binary, 13,332 multiclass
and 13,332 regression. The model saw explicitly typed categories in
30,000 presentations. In 12,463, at least one query level was absent
from that window's labeled support. None had missing inputs or more
than 64 columns.

One update contains four tables. An update can train both predictors.
The [first schedule](paper-v2-typed-a-windows.json) included 9,873
classification updates and 8,058 regression updates. The
[second schedule](paper-v2-typed-b-windows.json) had 9,880 and 8,058.
The new matched draws share those counts and positions. The older
control has different task frequencies and two different physical draws.
This is a test of replacing a population, including those changes.

## How to tell learning from transfer

| Update | Synthetic monitor A | Synthetic monitor B | Real development A | Real development B |
|---:|---:|---:|---:|---:|
| 0 | −.03553 | −.03727 | −.1478 | −.1685 |
| 5,000 | .39034 | .40250 | .30238 | .30095 |
| 10,000 | .42817 | .43428 | .33766 | .32583 |

See the verified training records for [A](paper-v2-typed-a-learning-10000.json)
and [B](paper-v2-typed-b-learning-10000.json). The monitor weights each
of 12 task and generator combinations equally. The real scores at zero
come from the identical [starting predictors](paper-real-2500.json).
Real scores use one prediction per task, averaged first over datasets
within each task, then equally over three tasks. On the 48 development
datasets the second half of training gained .03008 with a paired
95% interval [.02267, .03842]. Both seeds improved on 36 datasets.

| Final result | Earlier control | All graphs | Change | Paired 95% interval |
|---|---:|---:|---:|---|
| Binary, 29 datasets | .16124 | .16354 | +.00229 | [−.00573, +.00949] |
| Multiclass, 7 | .52109 | .50401 | −.01709 | [−.04350, +.00443] |
| Regression, 12 | .34670 | .32769 | −.01901 | [−.03202, −.00720] |
| Equal task weights | .34301 | .33174 | −.01127 | [−.02145, −.00267] |

The paired changes were −.00514 for A and −.01739 for B. The
[task contrasts](paper-typed-effect.json) use 10,000 draws of datasets
within task, keeping seeds paired. The mean advantage of all graphs
over the control has a **simultaneous interval of [−.02706, +.00078]**
after allowing for all 15 planned comparisons. Zero remains possible.
The graph-only model still trails the single-view released TabICLv2
reference by .10051. The comparison with a separate set of 192
[synthetic mechanism tests](evaluation-mix.md) also favored the
control by .03422, with a paired 95% interval [.02613, .04252].
Mechanism tests and the training monitor serve different purposes.

We also [excluded every real query with an exact labeled input match](unmatched-queries-typed.json).
All 48 datasets retained queries. Over the remaining 39,111 queries,
graph-only training scored .32216 and the original control scored
.33511. The paired change was −.01295, with a diagnostic 95% interval
of [−.02245, −.00435]. The [class breakdown](binary-transfer.md#what-did-more-exposure-change)
attributes the overall binary gain to better probabilities on the
more common class. The [input checks](feature-use.md#what-changed-after-training-only-on-new-graphs)
also show less benefit from intact category associations and extra
context rows on the graph-only model.

### Fresh tasks made by the same generator

There is a useful diagnostic contrast. The **separate 192
[graph tasks](graph-holdout.md)** come from the same generator as the
new training draw. They have 768 labeled rows each. The 192 independent
mechanism tests above use different generators and 512 labeled rows.
Each panel has 64 examples per task. The two panels answer different
questions and are scored separately.

| Panel or subset | Control | Graphs only | Paired change | 95% interval |
|---|---:|---:|---:|---|
| All 192 additional graphs | .40644 | .41712 | +.01068 | [+.00240, +.01985] |
| 144 with categories | .41438 | .42516 | +.01078 | [+.00181, +.02048] |
| 146 without repeated query inputs | .36705 | .37392 | +.00687 | [−.00114, +.01600] |
| 107 with categories and no repeated query inputs | .37513 | .38443 | +.00930 | [−.00088, +.02114] |

The [two seeds](graph-contrast-typed.json) gained .00572 and .01563
on fresh tasks from this generator. Shuffling query categories together
lowered skill by .27907 in the control and .25616 after graph training.
The models use the information in those columns. Part of the apparent
benefit can come from exact matches. The [overlap audit](graph-overlap-typed.json)
counts a match when an entire query input also appears among its
labeled rows. Restricting to tables with no such matches still gives
a positive mean difference. Its interval includes zero.

The graph predictor learned relationships that transfer to more graphs
from its own generator. Performance fell on both independent mechanisms
and real development data. Within-generator validation alone would have
supported a different choice.

## Why an increase in binary skill was insufficient

For the 16 binary datasets with a minority share below 20% in the
context, the graph model recovered **13.07%** of minority examples,
versus **15.98%** for the control and **27.81%** for the released
reference. The two seed changes from control were −2.26 and −3.56
percentage points. The mean change was −2.91 points, with an unadjusted
paired 95% interval of [−5.51, −.72] points. The other class went from
99.03% to 99.20% recall. Overall accuracy barely changed in this group,
from 91.63% to 91.57%. Across the 29 binary tasks the mean ROC AUC
increased from .80113 to .80474. Better ordering alone need not improve
which examples cross the decision boundary.

Mean skill rose .00804 on the other 13 binary datasets but fell .00238
in the imbalanced group. Across the 33 datasets with categorical inputs
the change was −.00550. Across the 15 numeric datasets it was −.00665.
These exploratory slices average datasets equally. Their composition
differs and their effects do not isolate a causal feature. Increasing the
fraction of typed columns alone is an inadequate prescription.

## Recoveries and cost

Both first attempts were interrupted. Seed A retained 500 updates.
Seed B retained the [initial state](initial-restart.md). All subsequent
segments started at verified boundaries. Both final fingerprints and
monitor evaluations were checked locally. The two runs retained six
reservations of $1.98519224 each, including both interrupted attempts,
for a combined upper bound of $11.91115344. This is a reservation
amount. Actual provider charges are recorded separately. Peak reported
device allocation on the completed segments ranged from 8.24 to
9.02 GiB. Successful worker times ranged from 1,232 to 1,659 seconds.

To reproduce the paired contrasts from the retained run folders and
the local evaluation reports, run the following in the same environment
as the [control](source-results.md). Keep private query reports local.

```bash
python "$DOC/source_effect.py" --root "$OUT" --reference "$BASE/reference.json" \
  --scale paper --candidate typed --control 10000 --out "$OUT/replay-typed-effect.json"
cmp "$OUT/replay-typed-effect.json" "$DOC/paper-typed-effect.json"
```
