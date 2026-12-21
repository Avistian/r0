# Instructor follow-up · When should training stop?

**20 minutes** after the [architecture lab](architecture.md). Use the
**Would you stop this run?** questions on the [worksheet](architecture-worksheet.md).
Open **How soon would we notice another collapse?** in the [offline
reader](../teaching.md). The solid bars use recorded checkpoints.
The hatched bars are exercises. Everyone should be able to explain
why a training loss curve alone cannot certify a useful predictor.

## 0–4 min · Separate the measurements

Draw three rectangles on the board. Put training, review and reporting
in separate rectangles. Give the group six cards.

| Card | Destination | What it can tell us |
|---|---|---|
| Frozen #367 training examples | Training | The optimizer sees features, support labels and query targets for its loss. |
| 256 fixed synthetic problems | Synthetic review on the worker | Whether the model retains performance on known types of question across four heights. |
| 96 held-out synthetic problems with shuffled-label controls | Independent health check | Whether the model uses the pairing of support features and labels. Compare GPU BF16 and CPU FP32. |
| Nine development datasets, two splits each | Local fast review | Whether task-balanced loss rises twice in succession. |
| 48 development datasets | Local stage review | Whether to allow a stage transition. The architecture comparison uses a different, fixed evaluation split on these same datasets. |
| 71-table D16 and #25 | Final reporting | Used once at the end. No access for monitoring, architecture choice or prior tuning. |

Review accepts a frozen copy of both heads. Only aggregate metrics,
checkpoint identity and a stop decision may return. A development loss
must never become a training target. Even repeated use without gradient
updates can bias selection. That is why the final reporting sets remain
closed.

## 4–9 min · Reconstruct an actual result

Select **A · Control · 36701** and the recorded **10k** point.
Students may wonder how regression RMSE can be 408.76 while the
aggregate loss is 0.512. Imagine quoting each price in thousands.
Raw RMSE changes by a factor of a thousand. The ratio to the error
of the context mean stays the same. Normalize each split first,
then average. Dividing two averages would weight the larger errors
more heavily.

| Step | Binary loss ratio | Multiclass loss ratio | Regression loss ratio | Equal task mean |
|---:|---:|---:|---:|---:|
| 0 | 1.42873 | 1.31316 | 0.99952 | 1.24713 |
| 5,000 | 0.86972 | 0.15559 | 0.56394 | 0.52975 |
| 10,000 | 0.87454 | 0.10061 | 0.56020 | 0.51179 |
| 15,000 | 0.86879 | 0.10357 | 0.55813 | 0.51016 |

The 10k row gives (0.87454 + 0.10061 + 0.56020) / 3 ≈ 0.51178.
Using the full precision gives 0.51179. The binary ratio actually
worsened a little. The average still improved. Have the class find
the main contributor before revealing the multiclass column.

The classification denominator is the log loss of the class frequencies
in the labeled context. For regression it is the query RMSE of the
context mean. The companion metrics let you inspect other aspects of
quality. For K classes the accuracy displayed is (K × accuracy − 1) /
(K − 1). A binary majority predictor can score highly when the rare
class is small. Check minority recall as well. R² compares squared
error with variation around the query mean. It can be negative.

The first 18 measurements were retrospective checks of the saved
0, 5k and 10k states. All six trajectories improved on both intervals.
Check the six [15k observations](../../../issue35/extended/fast-15000.json).
The mean across models fell from 0.50965 to 0.50689. All six
improved individually. In the worked example the multiclass ratio
rose a little while the overall loss fell. Explain why this causes
no stop, and why this alone cannot settle the comparison between
architectures. The final decision uses a different metric on all 48
development datasets.

## 9–14 min · Practice a stop and a recovery

Choose **Simulate two increases**. The first rise is a warning. A
second rise stops training. Choose **Simulate a tie between increases**.
The tie resets the streak, leaving one increase. **Simulate recovery**
ends below the starting value of the exercise and changes the best
snapshot. The simulated points have no per-task metrics.

The recovery manifest contains the last three fully committed states.
Each covers the two heads, optimizer moments, completed table count,
health data, validation markers and a digest of a durable event prefix.
A fourth slot is used while writing the next generation. A torn write
cannot erase the active state. A deliberately damaged pair of recent
checkpoints exercises recovery from the third. The tests use shortened
clocks to trigger the same transitions with a few CPU updates.

The development index separately retains three recent weight snapshots
and the best one, preferring the earlier step on a tie. A model snapshot
is enough to repeat the measurement. It cannot restore pending gradients
or optimizer history. Exact recovery also needs the same input sequence.
Never let rollback silently erase a failed review or replace the
experiment's declared endpoint.

## 14–18 min · Ask what a long-context claim covers

Select each context limit. Every split reserves 128 query rows and the
contexts grow by prefix. The fast review takes at most 2,048 labeled
rows. Among the 48 full datasets, 29 reach 4,096 labeled examples, 21
reach 10,000 and five reach 60,000. The five are four binary tasks and
one multiclass task. No real regression task in this panel can tell
us what happens with 60,000 labeled examples.

The separate synthetic probe has 180, 52, 18 and six tables at
1,024, 4,096, 10,240 and 60,000 total rows. The last bucket contains
two per task. Three quarters of rows are labeled except at 60,000,
where the training contract limits queries to 12,000. Eight inputs
per row limit cost. This catches failures on controlled long sequences.
It does not qualify 60,000 labeled examples, width 512 or the full
mixture. A change in the live generator also needs its own admission,
source, shape and overlap checks. A fixed panel alone never sees the
newly generated distribution.

## 18–20 min · Account for wall time

Ask for three clocks. The synthetic time divided by update time gives
extra seconds per second of optimization. Dividing by total worker
time gives the fraction of that worker spent on the probe. For a live
synchronous reviewer include snapshot and handoff time. If review starts
after a GPU exits, it adds elapsed time with no extra GPU occupancy.
In all cases record CPU load and the model profile. Neither speed nor
billing can be derived from the count of tables alone.

The [operator notes](../../../graph-supply/monitoring.md) give the
wiring and reproduction command. The [scope receipts](../../../graph-supply/review-lengths.json)
record the untrained fixture separately from the trained checkpoints.
Each model had six synthetic reviews including an opening pass. Across six workers they took 146.96 of
6,988.32 worker seconds, or 2.10%. A single trained fast review at
15k took between 33.05 and 104.69 seconds locally, depending on the
run and CPU load. A stopped GPU clock gives zero additional GPU
occupancy even if the class has to wait for results. The same
delay in a synchronous trainer can matter.

**Worked time budget.** The [trained control](../../../issue35/review-timing.md)
at 15k, seed 36701, took 5.12, 26.66 and 80.54 minutes for
one full pass at each successive cap on three local CPU threads.
Together they required 112.33 minutes and 288 splits. We used the
same weights for all three caps. A live stage also needs a starting
measurement on the same grid to decide whether it can advance.
Ask students to design a handoff that saves the weights and frees
the GPU before a long review, then blocks the next stage until the
result matches that exact checkpoint.
