# A one-million-table dress rehearsal

The question is whether one smaller TabICL-like learner can train continuously on the frozen
input stream, save recoverable state and survive all three context changes. Production approval
requires throughput, transfer and learning evidence in addition to a successful process exit.
This protocol records the decisions used in the rehearsal. It grants no authority to spend
or to start the 50M run.

## What counts as one table

Count a prepared table exactly once when its input appears in the committed learner history.
The consumer hashes its shape and all feature values after packing, treating both signs of
zero alike. A label, source number, graph address or checkpoint filename cannot turn a
duplicate input into a new table. The resume path rebuilds the set from each verified journal
prefix, including all earlier stages. A repeated matrix halts training.

Count graph fits separately. A typed binary graph can yield one through four draws from
the same fitted function. Each draw uses fresh observations. A failed continuation closes
the fit. The audit requires an original accepted draw, consecutive part numbers starting at
zero and one matching binary microbatch for all siblings. The addresses must be unique
across the whole run. These checks cannot establish that two independently fitted functions
are mathematically different. Count Equal-weight examples separately from graph fits.
Exclude refusals, unused speculative results, qualification tensors, repeated scoring
inputs and the initialization attempt that stopped before its first update.

The [address space](../../../scripts/graph_supply/campaign.py) starts after the production
range with a gap of 100,000 table positions. This protects future training addresses.
Shape draws start with seed 3678001 and increase by one per window.

## Freeze the inventory before observing losses

The [production allocation](../graph-supply/decision.md) is scaled down in blocks of
200 tables. Stage A retains the 51 source, class and binary-balance cells of the
[frozen mixture](../../../scripts/graph_supply/strata.py). There are 13 Equal-weight
positions per 200 in A. The larger stages use only graph sources.

| Stage | Tables | Cumulative | Row ceiling | Equal-weight | Window lengths | Validation context ceiling |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| A | 981,200 | 981,200 | 4,096 | 63,778 | 10,000 + 24 × 40,000 + 11,200 | 4,096 |
| B | 16,400 | 997,600 | 25,000 | 0 | 6 × 2,400 + 2,000 | 10,000 |
| C | 2,400 | 1,000,000 | 60,000 | 0 | 2 × 1,200 | 60,000 |

All three stages allow up to 512 columns. The variable-size C128M6 policy, support screen,
masks and balanced long stages stay on. The first 10,000 examples count toward A. At entry
each specialist also runs a forward and backward pass at exactly the stage ceiling × 512
using synthetic resident tensors. The optimizer takes no step on these tensors. Report the
largest live shape separately. The largest sampled height and width may occur in different
batches.

## A single chronology, two specialists

The [training plan](../../../scripts/rehearsal/plan.py) uses the medium v2 layout from
[the architecture screen](../issue35/README.md). Classification and quantile regression have
independent weights and optimizer moments. The two networks together contain 15,313,369
parameters. Only one runs on each microbatch. The training archive excludes all development
tables. The first worker loads the exact locally scored, randomly initialized tensor bytes.
A per-tensor fingerprint verifies agreement across host architectures.

The A100 uses BF16, compiled row processing, verified Flash attention and the FP32 Muon
implementation selected in the screen. Microbatch capacity depends on height and width.
One full table contributes one loss weight. Accumulate until at least 32 tables in A and B
or 16 in C, then divide by the actual table count before gradient clipping. A large
microbatch may exceed the target. Flush the last partial accumulation at each window end.

The learning-rate clock follows each specialist's share of its stage table budget.
After about 1% warmup it decays on a cosine. Peak rates are 0.0008, 0.000125 and 0.000025.
Gradient norm caps are 10, 10 and 1. Resume weights, both optimizers, input cursors and
safety history inside a stage. At a stage transition, require a completed parent, matched
weight fingerprints and validated reviews, then start fresh optimizer clocks. Retain the
last three recovery generations. The fast development monitor also keeps its best reviewed
snapshot and three most recent ones.

## Validation and decisions

1. Before every optimizer mutation, stop for a nonfinite loss or gradient. After warmup,
   record a loss above twice its moving baseline or a gradient norm above five times its
   baseline. Stop on three flagged steps among the last five for that specialist. Isolated
   hard tables still train. Later runs record the regression target tail at the learner.
2. At step zero, each 1,000 combined updates and each stage end, evaluate the same
   [256 synthetic tasks](../../../scripts/graph_supply/fixed_probe.py) at 1,024, 4,096,
   10,240 and 60,000 rows. Stop if a task's mean skill falls by more than 0.02 from
   its stage entry. Compare all four size buckets with equal weight.
3. At entry and each 5,000 combined updates, send a weight snapshot to the local operator
   for the fixed nine-dataset slice with a 2,048-label ceiling. Two consecutive increases
   in relative loss stop the stage. At each stage exit, require the full development
   score to equal or improve upon the corresponding entry score at that stage's context
   limit. A rejected snapshot confers no permission to resume.
4. Separately, export a matched development curve at initialization and after each of
   the 35 windows. Every point uses the same 48 local datasets, two frozen splits, 128
   queries per split and at most 4,096 labels. Keeping this limit constant isolates
   changes in the model from changes in available labels. Only the scheduled checks above
   affect training. The 71-table D16 reporting panel and issue #25 remain sealed.

For classification divide log loss by the loss of context class frequencies. For regression
divide RMSE by the RMSE of the context mean. Average the ratios within each task, then give
binary classification, multiclass classification and regression equal weight. Lower is
better. A score of one matches the context-only constants on average. Normalized accuracy
uses (K × accuracy − 1) / (K − 1). R² uses the query variance. These measures come from
the [local evaluator](../../../scripts/graph_supply/dev_panel.py).

### Local ranking diagnostics

The first curve points retained aggregate losses. They contained no probabilities.
After the request for live ROC AUC, the [local scorer](../../../scripts/rehearsal/roc.py)
re-evaluated saved weights on the same panel and required the original task metrics to
match within numeric tolerance. Subsequent points derive the two sets of metrics from
the same forward pass. Check the original split identifiers, class counts and snapshot
digest. Neither raw targets nor query scores leave the local evaluator.

For a binary task order the queries by the logit difference. For each multiclass label
order by its log probability against the remaining classes. Count the fraction of
positive and negative pairs in the correct order, granting half credit for each tie.
Average the defined one-vs-rest comparisons per split, then splits per dataset, then
datasets within task. Expose all undefined counts. This extra ranking score has no
role in optimizer, stopping or promotion decisions.

The input-size heatmap uses every consumed microbatch from the audited logs.
Table counts add the batch size. Feature cells add batch size times rows times
predictors. Model seconds are charged once per microbatch. The shape summaries
give table-weighted means and medians. Maximum height and maximum width are
reported separately from reaching both caps together.

## Read the clocks correctly

Each invocation requests one A100 80 GB, 64 CPU cores and 48 GiB of host memory.
There are 61 producer processes in A and 60 in B and C. Pinned memory and asynchronous
copy overlap the current step. The [timing code](../../../scripts/rehearsal/timings.py)
reports sums before taking ratios.

- Queue time starts when the learner finishes its prior step and ends when the next
  payload arrives, with a floor at zero. Log positive blocks and the subsets lasting at
  least 100 ms and one second. A zero-stall claim requires zero measured queue time.
- Exposed transfer includes work between arrival and usable tensors that could not hide
  behind compute. Active time sums model time, queue time and exposed transfer.
- Compute MFU divides the estimated training FLOPs by 312 TFLOP/s times model seconds.
  Active MFU uses active seconds. End-to-end worker MFU includes startup, compilation,
  validation, checkpointing and shutdown inside each measured invocation. The FLOP
  estimator uses the actual profile, head, schedule and dimensions and charges three
  forward passes per training step. These are model-based FLOP counts.
- Demand less than 5% exposed input wait and at least 30% active MFU for a throughput
  pass. Track 50% as the stretch goal. Require at most 72 GiB of peak allocated GPU
  memory. Report whether any batch reached 65–72 GiB, along with median and peak
  allocation, reserved memory and sampled host usage.
- Count the complete cost reservation before each submission, including a failed
  invocation. The rehearsal has a separate $75 gross ceiling. Show timed estimates,
  provider charges posted so far and the reservation ceiling independently.

A performance miss remains an observed failure of the production criteria. Measuring later
stages on this diagnostic run cannot promote the production campaign. The larger model
needs its own live measurements, especially at the long contexts.

## Follow a segment on the operator computer

The [local display](../../../scripts/rehearsal/live.py) reads a console stream.
Use a private working directory containing the operator's inventories, initial
review, frozen curve points and logs. Build the batch index once before running
the observer. It verifies all 35 shape hashes. The examples below read existing
files only. Use the project environment and a fresh destination.

```bash
export PYTHONPATH=src:scripts:scripts/mixture366:scripts/mixture367
root=outputs/rehearsal
mkdir -p outputs/reading
# Skip index creation if this directory already has the verified shape_index.json.
python -m rehearsal.live --root "$root" --index
python -m rehearsal.live --root "$root" --stage A --start 650000 \
  --out outputs/reading --static < "$root/jobs/a-770.log"
```

For the refreshing version, omit `--static` and pipe the operator's log stream
into the same reader. It copies messages to stdout. Pass the global count from
the beginning of that segment as `--start`, including earlier stages. A checkpoint
line may precede the last batch notice. It updates the saved count immediately.
The matching batch then supplies the specialist diagnostics. Neither message can
double the count. The first 290,000 tables predate the live counter suffix.
Their training history comes from the full journals.

The validation table labels each point by its actual training count. A change
compares the two latest available points on the same panel and splits. Local
CPU evaluation can lag training and finish out of order. An isolated increase
does not by itself establish that learning has stopped. Compare a longer run
of matched points and inspect the separate tasks. Synthetic skill uses a
different loss and an independent clock.

For each specialist, show the recent median of up to 50 batches separately
from the latest loss and maximum. The audited report also records medians per
window. Neither statistic caps or discards training examples. Reconstruct the
learning rate from actual tables applied and check every recorded optimizer
step against the [schedule](../../../scripts/rehearsal/dynamics.py).

See the [shape study](size-study.md) for a separate, untrained comparison of
changing the size distribution and changing the order of the same examples.

## Is validation loss still moving?

The [paired diagnostic](../../../scripts/rehearsal/paired.py) replays selected
weight snapshots locally. It uses the common 4,096-label ceiling for every point
and checks every original task metric before the comparison. It has no connection
to the trainer or the stopping rules. Keep split receipts in the private run
directory and export only aggregates.

For each dataset, average the same two loss ratios before and after the
additional training. Subtract the earlier value from the later one. Negative
means improvement. For each of 10,000 resamples with seed 3678001, draw datasets
with replacement within each task, keeping each pair together and retaining
the original 29, 7 and 12 dataset counts. Average the three task means equally.
Report the 2.5th and 97.5th percentiles. The win counts give each dataset one
vote, so the majority may disagree with the task-weighted mean.

This is a post-hoc check of sensitivity to the particular development datasets.
The intervals describe resampling this panel. They do not measure variation
across training seeds or provide independent evidence on the held-out tests.
An interval spanning zero calls for caution when interpreting a small change.

Run with the validated local development data and a new output file. The
private cache lets the operator score individual completed points using
`--at 890000 981200` without `--out` during training. A final export requires
the entire curve and all seven anchors.

```bash
python -m rehearsal.paired --root "$root" --tables "$local_development" \
  --threads 4 --out outputs/reading/paired.csv
```

## Carry the reference forward

The [aggregate report](../../../scripts/rehearsal/report.py) writes
`reference.csv` only after all 36 curve points and all 36 sets of rankings
match. The file joins task scores, both AUC measures, the stage and cumulative
optimizer clocks, training counts, the stage fraction, and identifiers for
the panel, weights and snapshot. Only the matching 4,096-label development
scores belong in this series. The entry and exit reviews at longer context
limits remain in `reviews.csv`.

For a new run, check the panel digest, label cap, query count, split count
and metric definitions first. Mark observed points by both cumulative table
count and stage fraction. Compare within a stage. A table count alone can
align entirely different training and learning-rate regimes. The rehearsal
provides a measured reference. The big run still needs its own entry reviews,
validation history and cost approval.

## Separate the effects of training and context length

In the [transfer grid](../../../scripts/rehearsal/transfer.py) each row of
the three-by-three experiment fixes the weights at an approved stage exit.
Each column fixes the monitoring scope. Compare down a column to ask what
more training did at a fixed context limit. Compare across a row to ask what
changing the available context did for a single set of weights. The split
identity is verified separately within each column. A comparison across
columns can also reflect the different split designs.

Seven cells already exist. The exit and subsequent entry reviews use the
same weights. The common curve covers every checkpoint with at most 4,096
labels. Only two new evaluations are required. Neither one feeds back to
the training gates. All work is local and uses the existing development
panel. Reject unapproved endpoints and preserve the original measurements.

```bash
python -m rehearsal.transfer --root "$root" --tables "$local_development" --at AC
python -m rehearsal.transfer --root "$root" --tables "$local_development" --at CB
python -m rehearsal.transfer --root "$root" --out outputs/reading/transfer.csv
```

The largest context has limited coverage. The 4,096-label ceiling is
reached by 20 binary, two multiclass and seven regression datasets. The
10,000-label ceiling is reached by 14, one and six. Only four binary and
one multiclass dataset reach 60,000 labels. No real development regression
dataset gets that far. The fixed synthetic suite includes just two
regression examples with 60,000 total rows. The rehearsal is a check on
execution and direction. It cannot certify 60k regression quality.

## Translate the rehearsal into capacity requirements

The [requirements calculation](../../../scripts/rehearsal/requirements.py)
uses the measured medium model in each stage. The production plan assigns
49,057,200, 822,400 and 120,400 tables. Multiply the observed active seconds
per table by the appropriate stage count and the worker rate. This leaves
out initialization, checkpoints and validation. A second scenario repeats
the entire successful-worker lifetime in proportion to table count,
including every cold start and idle review. Neither is a total invoice.
An additional column estimates the cost of the same worker if only the
measured producer service were limiting throughput. Producers run alongside
the model, so these amounts should never be added.

For sustained operation at less than 5% wait, service must exceed 95% of
the full-queue learner rate even under perfect overlap. At 30% active MFU,
both sides must process at least 0.30 × 312 trillion FLOPs/s divided by
the stage's measured FLOPs per table. This requirement changes with
model size, distribution and stage. A bigger prefetch buffer can bridge a
temporary shortfall. No finite buffer can make up a permanent deficit.
