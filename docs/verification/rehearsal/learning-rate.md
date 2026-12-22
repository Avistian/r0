# How the TabICLv2 stages change the learning rate

A schedule needs a unit. In the released TabICLv2 recipe the unit is an
optimizer update for one specialist. The rehearsal measures progress in
tables applied to that specialist. Both designs raise the rate briefly at
each stage transition and then lower it. One large r0 batch can move much
further along its curve than one small batch.

## The published training recipe

The [paper](https://arxiv.org/html/2602.11139v1) describes the curriculum.
The project publishes scripts for both specialists. The figures below come
from the actual arguments in the linked scripts.

| Stage | Optimizer updates per specialist | Warmup updates | Peak | Gradient norm limit | Rows | Source |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| 1 | 500,000 | 5,000 | 0.0008 | 10 | 1,024 | [Classification](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_clf_stage1.sh) and [regression](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_reg_stage1.sh) |
| 2 | 40,000 | 400 | 0.0001 | 10 | 400–10,240 | [Classification](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_clf_stage2.sh) and [regression](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_reg_stage2.sh) |
| 3 | 10,000 | 100 | 0.00002 | 1 | 400–60,000 | [Classification](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_clf_stage3.sh) and [regression](https://github.com/soda-inria/tabicl/blob/main/scripts/train_v2_reg_stage3.sh) |

Both tasks use Muon, a batch of 64, 1% linear warmup and a cosine ending at
0.0000001. The [scheduler](https://github.com/soda-inria/tabicl/blob/main/src/tabicl/train/optim.py)
supports restarts. These launches request one cycle per stage. A new stage
loads the preceding weights and starts a fresh optimizer and schedule.
A restart within a stage restores training state. The first-stage scripts
document a discrepancy with the paper. They use weight decay 0.01 with
the cautious variant disabled, matching what the authors say ran.

Given normalized progress `t` from 0 to 1 and peak `p`, the idealized rate
during warmup is `p × t / 0.01`. After warmup, let `u = (t − 0.01) / 0.99`.
Then the rate is `1e−7 + (p − 1e−7) × (1 + cos(πu)) / 2`. At 50.5% progress
it lies halfway between the peak and the floor. An optimizer only applies a
rate at a discrete update.

## What r0 actually trained

The [frozen rehearsal](../../../scripts/rehearsal/plan.py) used peaks of
0.0008, 0.000125 and 0.000025. The later two values are **25% above** the
released peaks. The gradient norm limits matched. The first 981,200 tables
all used the original stage A clock. A later-stage learning rate cannot
explain the plateau near the end of A.

In each stage and for each specialist, let `M` be the sum over windows of
the window table count divided by the accumulation threshold and rounded
up. The threshold was 32 in A and B, then 16 in C. The [actual clock](../../../scripts/graph_supply/learner.py)
uses `max(1, M × applied / goal)` at the update and warms up for
`max(1, round(0.01 × M))` ticks. These ticks are bookkeeping. A microbatch
that already exceeds the threshold can apply many more tables in one
update. The [journal audit](../../../scripts/rehearsal/dynamics.py) checks
each recorded learning rate independently, including partial windows.

For example, the A classifier trained on 654,171 tables in 4,161 updates.
Its upper bound was 20,459 updates. Applied updates contained 8 to 875
tables. The B classifier had only 198 actual updates. It started at about
0.0000486, reached 0.000125 and ended at 0.0000001. With so few updates
it takes very little time to traverse the warmup. A model can be learning
even if a combined stream of losses from unrelated tasks looks flat.

## What to compare next

The [opt-in check](../../../scripts/rehearsal/next_run/schedule.py) keeps
separate table clocks and follows the released peaks with an exact 1%
fraction and a minimum target of 64 tables per update. It verifies the
rate at every applied update and tests weight transfer with fresh moments.
This is a way to exercise the schedule with dynamic packing. An exact
replication would also require the same update count, batch size, model,
input distribution, context fractions and numerical implementation.

At constant batch size, the released split is 90.91%, 7.27%, 1.82% by
updates and by tables per model. The paper's models stop at 100 predictors.
The smaller r0 pair shares a single table budget across tasks and can see
512 predictors. Its 98.12%, 1.64%, 0.24% split by tables still assigns about
51%, 29%, 20% of scheduled medium-model matrix work to A, B and C. This
distinction is essential when estimating cost or judging long-context
coverage. Increasing both the mean size and the share of the tall stages
in one run would confound their effects.

Use matched shape inventories for a test of order. Change the split only in
a separate comparison. Report both table and update counts, the cost of each
stage, short-context retention and the results at the longest available
contexts. Never select a generator prior from the development scores.
