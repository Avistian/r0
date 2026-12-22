# A million tables before committing to fifty million

Two questions matter. Does the pretrained model learn something useful on
real data? How many real updates can the system sustain when the generator,
optimizer and validation loop share a clock?

**Keep Control as the starting baseline. Hold the 50M launch.**
Both runs processed one million distinct training matrices. The
[original #367 comparison](rising/results.md#original-tabarena-skill)
gave Control 0.36766 Skill and Rising 0.36199. Rising won 26 paired
comparisons but lost 11 of the 12 regression tasks. The paired
interval for the overall gap crosses zero. The apparent long-context
gain in the [five full-length datasets](rising/results.md#the-five-datasets-that-actually-had-60000-labels)
depends on one dataset. The [cost study](rising/pace.md) explains
why the cheapest projections still need a live throughput test.

## Read the experiment

1. Start with the [control results](control.md) and its
   [training protocol](protocol.md). They establish how a fixed-size
   distribution, short later stages and an initially conservative batcher
   behaved. The table caps were 4,096, 25,000 and 60,000 rows. A cap is
   distinct from a sampled mean.
2. Study [loss spikes](learning.md), [the learning-rate clock](learning-rate.md)
   and [size and cost](size-study.md). A noisy training objective, a
   stalled producer and weak validation scores need different diagnoses.
3. Inspect the [short qualification experiments](followup/design.md).
   These tests cover the largest legal shapes and the revised batcher.
   They contribute zero training tables to either curve.
4. Read the [rising curriculum](rising/protocol.md), including the early
   stops. The later recipe increases average height and width within each
   stage. It also changes the optimizer, target handling, batch schedule
   and stage split. A difference measures the whole recipe. To isolate
   ordering, a follow-up would hold the multiset of training inputs,
   update counts and other settings fixed and shuffle only the order.
5. Use the [comparison](rising/results.md) to decide what to test next.
   Follow the [54-second stall](rising/stall.md) from a blocked learner
   to a single refused proposal and a checked CPU optimization. See how a
   [four-table update](rising/updates.md) can occur near a checkpoint.
   Neither the development panel nor the rehearsal budget authorizes a
   production launch.
6. Study [separate CPU review](rising/offline.md) and [slower shape
   schedules](rising/pace.md). Both changes apply to future runs. The
   first removes accelerator time spent waiting for development results.
   The second changes how often large inputs appear.
7. Inspect the [91 / 7 / 2 main candidates](../pretrain/README.md). These
   plans supersede the exploratory splits for launch planning. They keep
   the 512-feature cap and leave both table count and funding undecided.

## Use the curves as references

The [control curve](control.csv) and [rising curve](rising/curve.csv)
report initialization and every complete window. The full precision
records and tensor snapshots stay with the operator. These compact tables
round the scores to eight decimal places. They report combined update
counts within each stage and across the run. A step updates only one
specialist. The detailed training records break down each clock by task.

* Compare relative loss at fixed applied table counts first. Lower is
  better. A value of one matches the context-only constants on average.
  A rising ROC AUC does not guarantee better calibrated probabilities.
  Negative R² can occur if predictions are worse than using the mean
  of the query labels.
* All points have the same 48 local development datasets, two frozen
  splits and 128 queries per split with up to 4,096 labels. The panel
  fingerprint is
  `d31840e39c486cc91a005547f24cb507e99c6c55c855173266ace3e3c063ce6b`.
  During the rehearsals the worker received aggregate scores for checks.
  It never received development rows. The final reporting panels remain separate.
* If the next job has a different length, compare both absolute counts
  and position within each stage. The first measures sample efficiency.
  The second compares progress through the schedule. Do not treat
  interpolated values as checkpoints. Use the actual larger model's
  entry checks and safety limits to decide whether to continue.
* `weights_sha256` identifies the evaluated tensors from both heads.
  A training checkpoint also contains state needed to resume, such as
  optimizer moments and the accepted input history. The compact CSV
  cannot restore a learner.

## Rebuild the local course without training

These commands read retained evidence. They assume the project environment,
a complete control directory `$control`, a complete rising directory
`$rising`, the sealed `$ledgers`, and the local reviews, frozen weights,
paired measurements and transfer grids described in the protocols.
The control also contains the two prior 15k readings. Use new output
directories. Set `$view` to an empty destination outside the checkout.
The input directories, linked job journals and bills are private.

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
lesson=docs/verification/rehearsal
mkdir -p "$view/Rising"
R0_REHEARSAL_ARM=control python -m rehearsal.report --root "$control" \
  --ledgers "$ledgers" --out "$control/rebuilt"
R0_REHEARSAL_ARM=rising python -m rehearsal.report --root "$rising" \
  --ledgers "$ledgers" --out "$rising/rebuilt"
python "$lesson/rehearsal_lesson.py" "$control/rebuilt" "$view/Development.html"
python "$lesson/rehearsal_lesson.py" "$rising/rebuilt" "$view/Rising/Development.html"
python "$lesson/size_study.py" "$view/SizeStudy.html"
python "$lesson/rising/reference_export.py" control "$control/rebuilt" \
  "$lesson/control.csv" --check
python "$lesson/rising/reference_export.py" rising "$rising/rebuilt" \
  "$lesson/rising/curve.csv" --check
R0_REHEARSAL_ARM=control python -m rehearsal.compare \
  --control "$control" --rising "$rising" \
  --left "$control/rebuilt" --right "$rising/rebuilt" --out "$view/numbers"
```

Set `$first` and `$second` to the two hourly cost reports and
`$bill1`, `$bill2`, `$bill3` to the reports from the stopped attempts.
The latter have separate run directories `$stop1`, `$stop2`, `$stop3`.
The analysis checks each compressed journal against its receipt and
reconciles retries with the source totals before rendering.

To include the comparison with the released predictor, set `$tables`
to the local development directory, `$tree` to the verified historical
tree reference JSON, and `$released` to the single-view reference directory
with its per-query records. The originals are described in the
[released reference](../issue367/tabicl/released.md). The following
offline evaluation checks the archived predictions and reuses the same
source, context and query identities. It never loads an upstream model.
Keep all three private input directories and the directory `$private`
outside the published course.

```sh
export PYTHONPATH="$lesson/rising:docs/verification/issue367/tabicl:$PYTHONPATH"
mkdir -p "$private"
python -m released_eval predict --tables "$tables" --arm control \
  --root "$control" --summary "$control/rebuilt" --out "$private/control.json"
python -m released_eval predict --tables "$tables" --arm rising \
  --root "$rising" --summary "$rising/rebuilt" --out "$private/rising.json"
python -m released_eval report --tables "$tables" --tree "$tree" --released "$released" \
  --left "$control/rebuilt" --right "$rising/rebuilt" --control "$private/control.json" \
  --rising "$private/rising.json" --out "$private/historical.json"
```

## Separate classification decisions from ranking

The comparison also reads the four local scorecards and their AUC
records. It checks the weights and binary split identities before
counting 29 datasets with two splits each. Both classes occur among the
queries on every split. A model can assign higher scores to minority
cases and still predict the majority on every query. A lower log loss
than the training-frequency baseline and useful minority recall measure
different things. Leave the hard decision rule fixed here. A later
deployment threshold needs separate calibration data.

## Check whether long contexts help on the same questions

The 60k group has four binary tasks, one multiclass task and no regression
task. It would be misleading to compare their mean with the score on all
48 datasets at 4k. For a secondary, fixed-membership comparison use the
same five tasks at 4,096, 10,000 and 60,000 labels. Take two splits each.
Within a split, hold the 128 query rows and class order fixed. Require
each shorter context to be a prefix of each longer one. The local script
checks all three panel fingerprints, both final models and both 60k scores
against the stage reviews. It reuses the already scored 4k predictions.
The longer repeats can take over an hour of local CPU time.

```sh
python -m nested_contexts measure --tables "$tables" --arm control \
  --root "$control" --summary "$control/rebuilt" --out "$private/control-lengths.json"
python -m nested_contexts measure --tables "$tables" --arm rising \
  --root "$rising" --summary "$rising/rebuilt" --out "$private/rising-lengths.json"
python -m nested_contexts report --left "$control/rebuilt" --right "$rising/rebuilt" \
  --control "$private/control-lengths.json" --rising "$private/rising-lengths.json" \
  --out "$private/lengths.json"
```

Mean log loss measures the predictions directly. Relative loss also
depends on how well a context-only constant predicts those queries.
The analysis averages the two splits inside a dataset and assigns equal
weight to all five datasets. It reports the smallest and largest mean
difference after omitting one dataset at a time. This measures sensitivity
to the choice of datasets and cannot replace a second pretraining seed.

## Keep the 48 datasets together when raising the cap

The two final checkpoints also support a paired comparison over all 48
datasets. The same 128 questions appear in each split at every cap.
Increasing the label limit from 4,096 to 10,000 adds context to 29
datasets. Raising it from 10,000 to 60,000 adds labels to 21. Only five
can supply all 60,000. The script reuses the saved 4k scores, the five
long-dataset repeats above and identical shorter episodes. It computes
80 additional split predictions per model, then checks all task means,
full and shorter groups, and R² against the independent transfer scores.

```sh
python -m context_change measure --tables "$tables" --arm control \
  --root "$control" --summary "$control/rebuilt" --nested "$private/control-lengths.json" \
  --out "$private/control-contexts.json"
python -m context_change measure --tables "$tables" --arm rising \
  --root "$rising" --summary "$rising/rebuilt" --nested "$private/rising-lengths.json" \
  --out "$private/rising-contexts.json"
python -m context_change report --left "$control/rebuilt" --right "$rising/rebuilt" \
  --control "$private/control-contexts.json" --rising "$private/rising-contexts.json" \
  --out "$private/contexts.json"
```

For each dataset, subtract the control's relative loss from the rising
model's loss. Subtract the gap at 4k from the gap at the higher limit.
Keep each dataset together across both lengths, both models and both
splits when resampling. A negative change favors rising as the context
grows. The control can still lead at both lengths.

## Size the next model

Start with the [storage calculation](rising/memory.md). It distinguishes
the memory held by both optimizers from the size of one activation
and from the peak measured in an earlier GPU trial.

Replay the verified table shapes and split oversized microbatches to
meet the larger model's estimated activation budget. Preserve every
table, task, width and height. For this memory calculation, use the
general paper-profile planner without the single-shape overrides.
Keep the original group boundaries even when more tables could fit.
Compare the theoretical larger-model price with a second calculation
at the [earlier A100 rates](../graph-supply/README.md). These include
two distinct experiments. One checked the three maximum sizes. The
other family of trials measured variable shapes at different CPU
allocations. They did not train either rehearsal.

```sh
R0_REHEARSAL_ARM=control python -m model_capacity --root "$control" \
  --out "$private/control-size.json"
R0_REHEARSAL_ARM=rising python -m model_capacity --root "$rising" \
  --out "$private/rising-size.json"
```

## Why a larger model needs a separate review process

Both rehearsals kept the GPU booked during each synchronous review.
Estimate how much the timeout risk would have increased with a larger
pair under that design. The [new path](rising/offline.md) releases the
worker before development scoring.
The optional [timing experiment](rising/review_capacity.py) loads only
shape metadata and uses random tensors. It runs both untrained profiles
locally with four CPU threads. Give it a quiet host. It can take over
an hour, mostly at the 60k cap.

```sh
python -m review_capacity --out "$private/review-time.jsonl"
```

The ratios compare forward passes after a short warm-up, excluding feature
preparation. Applying the ratio to a complete review is a sensitivity
test. File reads, transfers and the mix of shapes can change the slowdown.
Allow time for a complete CPU review before advancing to a new stage.
Use [the recorded timings](rising/review-time.jsonl) in place of a local
rerun to reproduce the original calculation. Omit `--review-timings`
below to skip this section.

## View the two comparisons

Generate the two pages. Omit `--lengths` and `--contexts` if the five-dataset
repeat is unavailable. Omit only `--contexts` if the full repeat is missing. Omit `--historical` to leave out the separate
40,837-query comparison when the original records are unavailable.

```sh
python "$lesson/rising/safety_lesson.py" \
  --first "$stop1" --second "$stop2" --third "$stop3" --ledgers "$ledgers" \
  --bill1 "$bill1" --bill2 "$bill2" --bill3 "$bill3" --out "$view/Safety.html"
python "$lesson/rising/comparison_lesson.py" \
  --control "$control/rebuilt" --rising "$rising/rebuilt" --comparison "$view/numbers" \
  --first "$first" --second "$second" --stop1 "$bill1" --stop2 "$bill2" --stop3 "$bill3" \
  --historical "$private/historical.json" --lengths "$private/lengths.json" \
  --contexts "$private/contexts.json" \
  --review-timings "$private/review-time.jsonl" \
  --capacity "$private/control-size.json" "$private/rising-size.json" \
  --ramp-out "$view/schedules" --out "$view/Comparison.html"
```

Open `Comparison.html` in a browser. The charts work offline. Select a
matched checkpoint or a common budget to compare learning. Switch context
limits to hold weights fixed. Inspect producer retries, peak memory and
the share of batches that actually filled the GPU. Finally switch the
stage allocation and the billing assumptions separately. Compare the number
of tables assigned to B and C with the number expected to exceed 4,096,
25,000 and 50,000 rows. Holding back a tenth of the budget shows what
the plan might accommodate with room for delays.

The final section estimates 50M with local CPU reviews outside the
training call. `--ramp-out` requires the two original `shape_index.json`
files, both capacity reports, charges through the final jobs and a new
destination. It writes the input periods, removed review clocks, 60
alternative plans and stage details as CSV. Omit this option if the inputs
are unavailable. Compare the projected spend, the slower-speed case,
and the number of examples over 25k and 50k rows. The last stage of
each plan contains 200 actual 60,000 × 512 training examples.
