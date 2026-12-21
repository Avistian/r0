# Instructor lab · Which tabular transformer would you scale?

**75 minutes.** Give teams the [worksheet](architecture-worksheet.md)
before opening **Layouts** in the [offline reader](../teaching.md).
For the first round, ask each team to write down a result that would
undermine its preferred design. Reveal each section in order.

By the end, students should be able to trace a query through four
attention layouts, reject a failed comparison, reproduce a paired effect
and distinguish a predictive improvement from an engineering improvement.
All inputs to this lesson are aggregate measurements already in the
repository. No cloud account, checkpoint or private dataset is required.

## Minutes 0–12 · Trace one prediction

**Start with the three-bedroom example.** The query gives you bedrooms,
area, location and many other features. Predict the price using similar
labeled houses. If another query can change your answer, the result
depends on who else happened to request a prediction.

The [paper notes](../../../../research/0035-tabular-architecture-evidence.md)
explain the design choices. Ask students to read the first diagrams
in the following papers and point to a difference in the r0 implementation.

| Source | Idea carried into the screen | What remains specific to r0 |
|---|---|---|
| [TabICLv2, §3](https://arxiv.org/html/2602.11139v2#S3) | Move from columns to rows to learning across examples | Our sizes, training draw and optimizer. The paper's own row compression ablation gives a reason to challenge C1. |
| [Mitra](https://arxiv.org/pdf/2510.21204#page=5), [Kumo Tabular](https://arxiv.org/pdf/2611.23001#page=3) and [LimiX](https://arxiv.org/pdf/2509.03505#page=4) | Ask how early information should move across both axes | B changes the order of the existing blocks. Depth, feature grouping, losses and readout stay fixed. |
| [Perceiver](https://proceedings.mlr.press/v139/jaegle21a.html) | Route many inputs through fewer receivers | C1 compresses one row at a time. |
| [Set Transformer](https://proceedings.mlr.press/v97/lee19d.html) | Learn summaries of a set | C2 tests a single compression of the support after a direct first read. |

None of these results estimate the published performance of Mitra, LimiX
or Kumo. Only the released TabICLv2 reference has a measured score here.

### What changes in code

Follow [input grouping](../../../../../src/r0/modules/model/lib/tabicl.py)
and the [attention order](../../../../../src/r0/modules/model/lib/tabicl_schedule.py).
The same encoding and readout apply to every layout.

1. Compute context-based ranks. The group at feature index j contains
   offsets 1, 2 and 4 modulo the width. A few features can already meet
   inside that projection. The full row becomes available later.
2. Embed context labels in the column representation. Each column block
   gathers only labeled states into a small bank. Cells read that bank.
3. Switch between the schedules below. Pool four states per row.
   Concatenate their 48-dimensional vectors for 192 channels in the
   small model. The medium model uses 4 × 80 = 320 channels.
4. Add context label information again. Read only the permitted keys.
   Return ten logits for classification or 999 quantiles for regression.
   Only query losses receive the query targets. Test independence by
   changing and deleting unrelated queries while keeping the first one.
   Small floating-point changes can arise from changing a kernel's shape.

| Model | Small schedule | Combined parameters | What could fail |
|---|---|---:|---|
| A · control | Column, column, row, row, dense context | 3,319,393 | Pair counts at large widths and contexts |
| B · interleaved | Column, row, column, row, dense context | 3,319,393 | Extra grid movement and retained state |
| C1 · latent rows | Two column blocks, two reads with 16 receivers, dense context | 3,320,545 | The summary misses a rare feature interaction |
| C2 · compressed context | As A through row pooling, one direct read, then 512 summary keys | 3,516,001 | A single useful labeled exception disappears |

B keeps pooling states on the row path. C1 uses four pooling states
and twelve additional vectors. The last row block in A and C1 computes
only four useful outputs. C2 keeps the original query path in the first
read. Its 512 slots are separate from the small model's 32 column
inducing states. Its extra parameters count toward the comparison.

**Board calculation.** With 512 features, the first row attention in A
has 516² = 266,256 query–key pairs per row and head. In C1 the count is
16 × 528 = 8,448. The ratio is 31.52. At eight features A needs only
144 pairs while C1 needs 384. The answer depends on width. Ask which
terms are missing from the ratio. Projection, feed-forward, column and
context work, backward computation and memory traffic all take time.

## Minutes 12–25 · Expose the collapse

See the [original diagnostic](../../../issue35/diagnostic/README.md).
The first four models ran for 7,500 updates with two seeds each.
A's pinball loss at seed 36701 averaged 0.27846 in the first 500
steps and 0.2626 in the last 500. A sensible unconditional distribution
can reduce this loss. The test we need concerns conditional prediction.

1. Keep the 768 context feature rows, their label distribution and
   the 256 queries fixed. Randomly reassign just the context labels.
   The model still sees the same number of cheap and expensive houses.
   Only their link to the features is lost.
2. Measure the error increase on 24 synthetic regression problems.
   A at seed 36701 goes from 0.9567686 to 0.9567691 standardized RMSE.
   B at seed 36702 goes from 0.7351051 to 0.9636248. The median ratios
   of predicted to true query standard deviation are 0.00000388 and
   0.65583 respectively. The diagnostic targets the association between
   features and labels. It does not by itself establish generalization.
3. Inspect the hidden states. In the failed control the relative
   variation among queries falls from 0.00619 to 0.000795 through
   the in-context stack. Variation across all 999 output channels is
   also tiny. Averaging the quantiles cannot explain the whole failure.
4. Check a second measurement. Seven models times twelve real regression
   datasets gives 84 near-constant results among 96. This count uses
   a spread ratio below 0.001. The health intervention and the real
   spread check have different samples and purposes.

**Decision.** Exclude the whole first comparison. Picking the one survivor
would reward a layout for a particular interaction with initialization or
training stability. Keep the failures and every reservation in the record.

## Minutes 25–36 · Make one common repair

Use the [repair plan](../../../issue35/repair-plan.md) and
[pilot measurements](../../../issue35/small/pilot.json).
Start with the same small A and seed 36701. Compare the first 1,500
steps of two 5,000-step schedules. Check 12 binary, 12 multiclass and
24 regression windows without consulting development scores.

- The original recipe used fused AdamW with a cosine floor at 10% of
  peak. One pilot kept that recipe and scaled the initial attention
  and feed-forward residual output weights by 0.1.
- The other pilot restored the original initialization and the
  [full FP32 Muon implementation](../../../../../scripts/mixture367/tabicl_optimization.py).
  This includes vectors and combined query, key and value projections.
  Momentum is 0.9 and weight decay 0.01. The rate warms up over 1% of
  the steps to 0.0008 and decays to 10⁻⁷. The experiment identifies
  a useful recipe. A factorial follow-up would be needed to separate
  the optimizer effect from the learning-rate floor.

| Pilot | Task | Constant error minus correct | Shuffled minus correct | Median spread |
|---|---|---:|---:|---:|
| Muon | Binary | 0.082224 | 0.083048 | 0.099126 |
| Muon | Multiclass | 0.124495 | 0.140995 | 0.275431 |
| Muon | Regression | 0.277747 | 0.288162 | 0.674090 |
| Scaled residuals | Regression | −0.000319 | 0.000006 | 0.000505 |

For each classification task both improvements must reach 0.005 Brier
and spread must reach 0.02 in total variation. On regression they must
reach 0.05 standardized RMSE and 0.10 relative spread. The scaled
initialization also failed on classification. Muon passed all nine checks.

Restart **all eight** small cells. Use separate classification and
regression weights, train on the same sequence of views within each
seed, and keep BF16 activations and FP32 master parameters. Average
losses for each active specialist separately and clip its gradient
norm at 10. A step with three classification problems and one regression
problem contributes their mean classification loss and the single
regression loss. An absent task skips the step, including decay.

The [repaired screen](../../../issue35/analysis.md) has zero collapsed
pairs out of 96. All eight final checkpoints passed separate GPU and
CPU confirmations. The small scores are A 0.30458, B 0.30534,
C1 0.30186 and C2 0.28053. C2 lost 0.02405 against A and missed the
per-task floor. Retain the three layouts within 0.01 of the best
and start them from scratch at medium width. The small weights cannot
initialize the larger tensors directly.

## Minutes 36–47 · Count the evidence once

The [frozen recipe](../../../issue35/long-plan.md) contains 9,351
graph sources and 649 Equal-weight sources. This realized quota is
slightly different from a repeating 187 + 13 schedule. A source
has 3,072 labeled rows and 1,024 query rows. Shuffle labeled rows
within class, deal them across the four windows and take every fourth
query. Each update uses four different source views.

| Scope at 10k | Views processed | Distinct model inputs | Sources |
|---|---:|---:|---:|
| One seed of A | 40,000 | 40,000 | 10,000 |
| Both seeds of A | 80,000 | 40,000 | 10,000 |
| Both seeds of A, B and C1 | 240,000 | 40,000 | 10,000 |

Each seed sees 13,336 binary, 13,332 multiclass and 13,332 regression
views. The first seed activates the classifier in 9,873 updates and the
regressor in 8,058. Their sum exceeds 10,000 because an update can
contain both. Distinguish exposure count from optimizer steps.

**Two checks for repetition.** The [content audit](../../../issue35/uniqueness.md)
normalizes signed zero and sorts rows. Even dropping targets leaves
40,000 distinct inputs. An [additional audit](../../../issue35/overlap.md)
ignores row and column order and the context split. Still no duplicate
or overlap with the 96 monitors. Inside a view, 179,966 of 10,240,000
training queries match a context feature vector. Of those, 162,399
already matched before encoding. Discrete and repeated values are
possible even in independently sampled rows. Excluding exact matches
from the 48 development datasets leaves 38,447 queries. A, B and C1
still improve in the second half.

**Projecting to 50 million positions.** The
[screened trial](../../../graph-supply/screen-supply.md) measured
91,057 delivered graph fits, 21,143 later draws, 7,800 Equal-weight
deliveries and 253,975 refusals. Use the 120,000 deliveries as the
denominator. Only the 49,057,200 stage A positions allow reuse.

- Equal-weight delivers 49,057,200 × 13 / 200 = 3,188,718.
- Additional draws give round(49,057,200 × 21,143 / 120,000) = 8,643,470.
- The remaining 38,167,812 positions require first deliveries from graph
  fits, including 822,400 in B and 120,400 in C.

These are projections. The generator can return different rates at
scale. Require a disjoint allocation of seeds and row windows, then
track content hashes, fit identity and delivery count separately. Even
a unique table can teach the same function as an earlier table.

## Minutes 47–63 · Ask what changed the result

The medium model has width 80, eight heads, 64 column summaries and
eight in-context layers. Its two specialists total 15,313,369 parameters
for A and B, 15,315,289 for C1. For each seed, all 612 shared state
tensors match at initialization. All four training windows are consumed,
so set aside 96 independent synthetic monitors, 32 per task. Check
training health during the run, retain the exact midpoint, and compare
the final BF16 and independent FP32 results. Stop on nonfinite updates,
a failed midpoint regression check or an invalid continuation. Perform
the real development evaluation locally after training.

**Write the estimator on the board.** Compute Brier scores for each
classification dataset and RMSE for each regression dataset. The
constant predictor uses context frequencies or the context mean.
Transform each seed's error separately using the worksheet formula.
Subtract A, pair the two seeds within each dataset, average the datasets
within their task, then take the mean of the three tasks. This treats
each of seven multiclass datasets as 1/21 of the decision, compared
with 1/87 for each of the 29 binary datasets. A dataset with more
queries cannot take over the panel.

**Answer for dataset 3.** A scores 0.79592 and 0.71025. C1 scores
0.88278 and 0.81200. The differences are +0.08686 and +0.10175, with
mean +0.09430. Transforming the average error would be a different
estimator. Use the [raw paired errors](../../../issue35/medium/errors-10000.csv)
to avoid rounding until the final line.

| Layout | 5k | 10k | Change over time | Change vs A at 10k |
|---|---:|---:|---:|---:|
| A | 0.31768 | 0.33874 | +0.02106 | 0 |
| B | 0.32059 | 0.33983 | +0.01924 | +0.00109 |
| C1 | 0.32002 | 0.34107 | +0.02105 | +0.00233 |

**Run two different tests.** For duration, compare a model against
its own 5,000-update checkpoint in the same 10,000-update schedule.
For layout, compare models at 10,000 steps. In each of 10,000
replicates draw datasets with replacement inside each task, keeping
both seeds and each model's paired errors together. All three duration
intervals lie above zero. The paired 95% C1 lead interval is
[−0.00468, +0.01295]. Removing dataset 3 and recomputing the
multiclass mean puts C1 0.00253 behind. Restore it for the decision.
The [full comparison](../../../issue35/medium/README.md) retains A.
Two seeds leave variation over future training runs poorly measured.

The historical wider r0 control scored 0.34911 at 10,000 steps and
the released TabICLv2 predictor scored 0.43225. Initialization, data,
training scale and preprocessing differ. Keep these reference scores
outside the paired confidence intervals. The separate reporting set
has no role in this exercise.

## Minutes 63–75 · Test the recommendation

**Rare outcomes.** For A at 10k, a default cutoff yields about 15 true
alerts per 100 actual positives and nine false alarms per 1,000 actual
negatives. Calling positives above the context rate yields about 84 and
425 respectively. Both use identical probabilities. These rates average
datasets and seeds equally. A threshold needs an explicit cost for
misses and false alarms and [independent validation](../../../issue35/medium/thresholds.csv).

**Hardware.** The [capacity check](../../../issue35/longer-verification.md)
uses one A100 PCIe, compiled row execution, packed attention, Flash
dispatch checks and checkpoint recomputation at large heights.
At 10,240 × 512 C1 averages 1.069 s per update versus 1.335 s for A.
Both peak near 5.97 GiB. B peaks near 9.95 GiB. C1 does fewer counted
operations, so the faster update also has lower MFU. Actual training
runs process four 1,024-row views sequentially, with median width 29.
Their 0.60–0.80% MFU misses the 30% target by a wide margin. The
[systems lab](optimization.md) covers batching. Benchmark A and C1
with matched buckets and GPU variants before paying for scale.

**Cost at 10k.** The medium block had a separate $50 gross allowance.
Reserving $24.49300728 for the survey and twelve training calls left
$25.50699272 for the follow-up. Using the $10.90 in posted compute
to plan more work would have violated the reservation limit. The earlier failed and
repaired small screen has its [own ledger](../../../issue35/costs.md).

**Continuation.** The [predeclared plan](../../../issue35/extension-plan.md)
tests whether the effect grows. Two archived draws share 6,654 of
10,000 physical sources. Exclude every parent source, preserve all
51 quotas and log rejected candidates. Prefer 10,000 fresh sources
with two disjoint views apiece. An alternative with at most four
views per source requires the same quality checks. Verify all six
parent checkpoints before starting a fresh lower-rate schedule. The
first 50 steps warm up to 0.0001, then decay to 10⁻⁷. The 12,500
checkpoint is diagnostic. The 15,000 endpoint is the only decision.
For a promotion require the original gain, task and memory thresholds,
both seed differences above zero and a positive lower bound at 98.75%
coverage for two challengers and two medium endpoints. Repeated use
of a development panel still limits the scientific claim.

**Stop here for a vote.** Then teach the [checkpoint exercise](validation.md)
and [return at 15k](continuation.md) to put the class decision to a test.

## Marking guide · 20 points

- **Four** for tracing the information available at each stage, including
  the query boundary and both width calculations.
- **Four** for rejecting the original comparison, reproducing the
  intervention and explaining the optimizer confound.
- **Four** for separating sources, views, exposures and fitted graphs,
  and citing one measured overlap count.
- **Four** for correct per-seed Skill, the omission calculation,
  the bootstrap unit and a decision using the full panel.
- **Four** for a follow-up that accounts for rare outcomes, measured
  speed, the reservation cap and a concrete stopping rule.

## Replay the lesson

Build the [complete offline reader](../teaching.md) or run
`python docs/verification/issue367/tabicl/course_book.py --out class.html`
from the repository root in the project environment. Use a fresh
filename. Open **Layouts** and choose **Medium · 10,000**, **C1**,
**Both**, then **Find largest shift**. The signed differences should
be +0.00233 and −0.00253. Use the [independent command-line replay](../../../issue35/longer-replay.md)
to check the decisions against the published errors.

For a classroom calculation, copy [paired_changes.py](paired_changes.py)
and the two medium error tables. In the packaged lesson use the
commands on the Evidence page. In the checkout run the following
from the repository root.

```bash
DOC=docs/verification/issue367/tabicl/course
MEDIUM=docs/verification/issue35/medium
python "$DOC/paired_changes.py" "$MEDIUM/errors-5000.csv" "$MEDIUM/errors-10000.csv"
```

Only Python 3.10 or later is needed. The optional `--intervals`
flag uses NumPy. Read `gain` as a change within the model and
`lead` as its difference from A at the endpoint. The `low` and
`high` pairs show which dataset was omitted and the remaining lead.
Have teams explain why the same omission removes two observations.
The 98.75% interval is for the follow-up with two medium endpoints.
It did not determine the original 10k decision.

Continue with [when to stop training](validation.md). Have teams
predict what happens on two consecutive increases, an intervening tie
and a failed full-stage check before using the simulator.
