# Attention stability during long pretraining

## Numerical problem

The classification gradients started to grow as the first in-context layer learned
very large attention scores. Before adaptive sampling began, the RMS magnitude of
the scaled queries on a fixed set of fresh 1,024-row binary problems was already
about 230 at 7.57M tables. It reached 3,075 at 8.05M. The original controller
clips the full gradient norm at 10 and flags isolated spikes against a moving
baseline. A sustained increase can raise that baseline while the fraction of
clipped updates keeps growing. Between steps 66,000 and 67,000, 355 of 660
classification updates reached the gradient limit.

## How to distinguish a data change from a numerical problem

Hold weights and inputs fixed. Change the arithmetic only in the first
in-context attention operator. Compare FP32 attention, BF16 inputs rounded
back to FP32 before attention, and BF16 attention. Repeat with gradients
disabled for queries and keys while keeping the value path. A large gradient
with similar predictions can indicate a backward precision problem.

On a CPU diagnostic batch of eight binary graph tables at 256 by 8, the
pre-clip norm was 0.926 in FP32, 1.120 with rounded inputs and 89.240 in
BF16. With the BF16 query and key paths detached, the norm was 0.932.
This isolates sensitivity in that operator in the CPU reproduction.
The GPU kernel, future training quality and the effect of adaptive sampling
each need separate measurements.

## Intervention

The [training guard](../../../scripts/pretrain/score_guard.py) adapts the per-head
weight rescaling described in [Kimi K2](https://arxiv.org/abs/2507.20534).
The replay from 7.57M and later segments monitor classifier block 0 and
regression blocks 0, 1, 2 and 9, counting from zero. The trainer samples up to
32 evenly spaced support
positions per table and reconstructs their query and key projections in FP32.
The learned length scale still uses the full context length. It collects the
largest absolute score per head over all accumulated microbatches.

Once the normal optimizer has completed its update, multiply the affected
query and key projection weights and biases by the square root of
`min(1, 100 / maximum)`, treating a zero maximum as a factor of one.
Use 100 for classification and replace it with 500 for regression.
Values, other heads, optimizer history and the learning-rate
clock are unchanged by this correction. The probe reads no query rows or
held-out targets. The 32 by 32 sample keeps memory bounded at long contexts.
Sampling, nonlinear query scaling and the intervening optimizer step mean
the thresholds trigger a correction. Individual scores can still exceed them.

The correction finishes before validation or checkpointing. The next step
rebuilds the packed projections from the corrected model. The replay audit
checks every optimizer step against both the worker trace and the stored
journal, including accumulated batch counts, eight maxima per block and the count
of corrected heads. There is no guard state to restore between complete
updates. Warmup and the inference architecture stay unchanged.

## Acceptance and monitoring

A CPU check used four synthetic calibration tables and a disjoint 96-table
sample across 12 batches, with two, four or eight classes. Applying the
correction once to a frozen copy reduced median gradient norm from 106.506
to 1.580. The largest norm went from 356.905 to 4.513. Mean Skill went from
0.52563 to 0.52579 and cross-entropy from 0.44853 to 0.44868.

## Regression and the rollback

In a separate matched 1,024-row synthetic diagnostic, the largest sampled
regression score increased from 400 at 6.49M to 2,218 at 7.57M and 10,332
at 8.17M. The increase affected four blocks. In the 8.17M measurement the
largest value in the other seven blocks with support receivers was 45.
The final block in the compact schedule has query receivers only and is
excluded. These observations identify a risk, without establishing which
part of the regression decline it caused.

We retained the verified model and optimizer pair from 7.57M. On four
new regression calibration tables, a threshold of 500 reduced the measured
peak from 2,170 to 498. A separate set of 24 regression problems across
four shapes measured mean Skill 0.76425 before and 0.76395 after correction,
with mean gradient norm 0.203 and 0.176. A BF16 sensitivity check on four
of those tables gave Skill 0.70203 and 0.70608. Only in-context attention
used BF16 in this CPU check. No real-data score entered the correction.
The 7.57M parent preceded sustained clipping. Discard all later updates
of the original attempt, including the 8.29M save. Charge that attempt
in full, then replay the same schedule with both optimizer clocks restored.

Recheck the fraction of gradients above 10, sampled scores, corrected heads,
finite weights, input wait and memory during the live run. Compare the next
synthetic and CPU development reviews with their original baselines. This
test leaves future model quality open. Retain the quality stop and all
previous campaign reservations.

[Tests for accumulation, restoration, support isolation and audit](../../../tests/generation/test_pretrain_attention_guard.py)

## Second stop and the column path at 11.21M

At classifier update 61,315, three of five gradients triggered the alarm.
The last norm was 49.49 against a limit of 23.06. Loss was 0.3691 against
a limit of 0.8289. The supervisor kept the last complete save at combined
update 91,778. It excluded 35,847 subsequent applied tables. The worker's
original exit code and full reservation remain in the campaign history.

The existing classifier correction monitors the first in-context block.
A different path, where each cell reads the learned inducing states, reached
an absolute score of about 356,000 in a CPU reproduction. Large offsets in
these scores can make the softmax backward pass sensitive to BF16 rounding.
A CPU approximation rounded Q, K, V, probabilities, output and gradient
inputs around FP32 matrix products. It cannot reproduce the exact A100 kernel.

For subsequent metered segments, measure each of 24 classifier heads across
three column broadcasts. Sample up to 32 column groups and 16 support
rows per group per call. The keys come from up to 128 support-derived
inducing states. Record the maxima across chunks, recomputations and
accumulated microbatches. After the optimizer update, scale the query and
key weights and biases of an affected head by the square root of
500 divided by its measured maximum. Leave value weights, regression,
optimizer clocks, alarm thresholds and inference unchanged. The first
update after restore still runs with the original checkpoint weights.

On two calibration tables, the implemented correction matched an independent
projection and adjusted 19 heads. On 24 further synthetic classification
tables in 12 matched batches, the approximate mean gradient norm changed
from 43.84 to 5.45 and its maximum from 161.54 to 15.49. Mean Skill fell from
0.62662 to 0.61966. Cross-entropy rose from 0.32360 to 0.32982. A separate
rounded-forward check on 24 tables produced mean Skill of 0.46176 and
0.46388. All 192 diagnostic inputs were disjoint from the 11.21M committed
inputs. Watch actual gradients, minority recall, paired development
loss and Skill before drawing conclusions about longer-term learning.

[Tests for the column correction, restart and receipts](../../../tests/generation/test_pretrain_column_guard.py)
