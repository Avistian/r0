# Does it help to tell the transformer which columns are categorical?

**This experiment gives no clear gain on real data.** Explicitly marking
the categories during training changed the small model's mean development
skill by −.00113 compared with providing their numeric codes. The paired
95% interval was [−.00735, +.00488]. Both seeds had small negative point
estimates. This result leaves room for small effects in either direction.

## Isolate one change

Take the same 10,000 synthetic graphs. Train twice on each seed. In one
run a categorical predictor is identified as categorical. In the other,
recover its integer code and pass it through the ordinary numeric path.
Use the same labels, feature order, row windows, initialization, batch
order and optimizer. In both runs present the evaluation tables with
their original feature types. This tests how the learner was trained.
It does not test whether to remove categorical variables from the prior.

The [training design](graph-training.md) specifies how we map tokens back
to numeric codes. The [small transformer](second-scale.md) has 333,921
parameters in two task predictors. Each run has 10,000 updates with
four tables per update. Each table supplies 768 labeled rows and 256
queries. We replayed steps 0, 5,000 and 10,000 from the saved evidence.
The labels on the 48 real datasets had no role in training.

## Start with the two seeds

Use symmetric skill against a constant. Higher is better. Give the
binary, multiclass and regression means equal weight. The final two
rows form the comparison with the same physical graphs and label order.

| Small transformer at 10,000 | Seed A | Seed B | Mean | Binary | Multiclass | Regression |
|---|---:|---:|---:|---:|---:|---:|
| Original four-source control | .26831 | .27349 | .27090 | .13257 | .40934 | .27079 |
| Graphs with integer codes | .22811 | .25233 | .24022 | .13810 | .34755 | .23501 |
| Graphs with explicit categories | .22740 | .25079 | .23909 | .13316 | .34700 | .23713 |

All three responded to shuffling context labels. None cleared both the
paired linear and nearest-neighbor checks. This makes the small model a
useful diagnostic and a poor basis for choosing among training recipes.

## Compare identical tasks

The next table subtracts the numeric-code model from the explicit-category
model. Report both trained seeds. The intervals resample paired datasets
or synthetic problems according to each panel's design. They are nominal
95% intervals.

| Panel | Seed A | Seed B | Mean | Interval |
|---|---:|---:|---:|---:|
| 48 real development datasets | −.00071 | −.00154 | −.00113 | [−.00735, +.00488] |
| 192 fresh graphs | −.00219 | +.00102 | −.00059 | [−.00633, +.00556] |

On the 33 real datasets with categorical features the differences were
−.00216 and −.00536. Excluding exact query-to-context feature matches
left 39,111 queries and all 48 datasets. Mean skill was .23288 with
explicit types and .23388 with integer codes. On the separate 192
mechanism problems, explicit types lost .00872, with a paired interval
of [−.01194, −.00532]. The mechanism problems test selected functions.
They represent a different population from the fresh graphs and the
real development datasets.

## How much changes with scale?

Replacing the entire four-source control with explicitly typed graphs
changed mean real skill by −.03181 on the small CPU transformer and
−.01127 on the 56M GPU transformer. The [paired difference between these
effects](both-typed-effect.json) was +.02054 [+.00772, +.03655]. The
two experiments differ in precision, model dimensions, grouping and
device. The contrast combines those changes. The larger model did not
repeat the numeric-code ablation.

In class, first ask which of the three rows isolates the effect of
category representation. Then ask which comparison would settle whether
the larger model needs a different categorical encoder. A useful next
experiment would keep the large model, graph identities and task
positions fixed and change only that representation.

## Inspect the records

- [Two training representations](cpu-typed-minus-codes.json) and
  [graph draw versus the original control](cpu-typed-effect.json).
- [Fresh-graph comparison](graph-contrast-cpu.json) and
  [results without exact support matches](graph-overlap-cpu.json).
- [Real queries without exact matches](unmatched-queries-cpu.json) and
  [class-specific probability errors](binary-transfer-cpu.json).
- The four replay receipts use explicit types for [seed A](cpu-v2-typed-a-replay.json)
  and [seed B](cpu-v2-typed-b-replay.json), or codes for [seed A](cpu-v2-codes-a-replay.json)
  and [seed B](cpu-v2-codes-b-replay.json).

Run [the original protocol](graph-training.md) in the full research
checkout to repeat the paired comparison. The course archive retains
aggregate measurements. It omits the private predictions and real data.
