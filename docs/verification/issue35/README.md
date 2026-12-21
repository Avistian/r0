# Which tabular transformer should r0 scale next?

For teaching, use the [interactive offline reader](../issue367/tabicl/teaching.md),
[class worksheet](../issue367/tabicl/course/architecture-worksheet.md) and
[worked lesson](../issue367/tabicl/course/architecture.md). Each activity
uses the recorded errors, health checks and timing measurements below.

**[Keep A after 15,000 updates.](extended/README.md)** Latent rows
led by 0.00233 Skill at [10k](medium/README.md) and 0.00074 at 15k.
One seed favored each layout at 15k. Neither challenger passed the
predeclared promotion rule. The 60k × 512 timing makes C1 worth
testing for speed. It does not settle the accuracy question.

Follow the [fresh draw](extension-data.md), [training and validation
record](extended-verification.md), [timing study](review-timing.md)
and [replay guide](extension-replay.md). The [15-minute continuation
lesson](../issue367/tabicl/course/continuation.md) explains the paired
calculation. The [input audit](uniqueness.md) distinguishes training
views, sources and the proposed 50M-table campaign.

## Initial small comparison

On the frozen #367 draw the
interleaved model finished 0.00077 Skill ahead. That small lead changed
sign across seeds. None of the three challengers met the 0.01 promotion
threshold. The control, interleaved model and latent rows all remain
within 0.01 of the best. Those three advanced to the follow-up.

The training repair made this comparison possible. With the original
recipe, 84 of 96 regression dataset–model pairs gave almost constant
predictions. With the common repair, **zero of 96** did. All eight final
models passed a separate test of whether they use the association between
features and context labels, in both GPU BF16 and CPU FP32.

| Model | Final Skill | Change from A | Paired 95% interval for change | Decision |
|---|---:|---:|---:|---|
| A · TabICL-like control | 0.30458 | — | — | Keep as reference |
| B · Interleaved attention | 0.30534 | +0.00077 | [−0.00478, +0.00635] | Retain for confirmation |
| C1 · Latent rows | 0.30186 | −0.00271 | [−0.00686, +0.00164] | Retain for confirmation |
| C2 · Compressed context | 0.28053 | −0.02405 | [−0.03786, −0.01464] | Drop this configuration |

Higher Skill means lower error relative to a context-only constant.
The [full analysis](analysis.md) explains the paired estimates, traces two
datasets back to their errors, and checks confidence, residuals and speed.
All four models struggle to identify the rare class at the default
decision threshold. All fit at 10,240 × 512 in this width. All miss the
30% model FLOP utilization (MFU) floor.

![Paired differences from the control by task, with 95% bootstrap intervals](small/effects.svg)

### Explore the two seeds in a browser

From the root of the checkout, run this once using Python 3.12.

```bash
mkdir -p outputs
python docs/verification/issue35/explore.py outputs/architecture35.html
```

Open the generated file locally. Choose **B** and click **Lowest Δ Skill**.
Dataset 21 has a small improvement on one seed and a larger setback on
the other. Try **Highest Δ Skill** to see how dataset 45 differs. Choose
another challenger, filter by task or inspect any dot by dataset number.
The [generator](explore.py) combines the [page template](screen.html.in)
and the public numeric summaries into a single offline file. It requires a
fresh output filename. No model checkpoints, packages or server are needed.

The [frozen plan](plan.md), [training amendment](repair-plan.md),
[decision record](small/decision.json), [costs](costs.md),
[reproduction guide](reproduce.md), [review](review.md) and
[local checks](verification.md) accompany this study. The additional
$50 authorization covered the excluded screen and the repair. The ledger
reserved $39.99 including failures. The [billing report](posted.json)
matched $15.42 so far, with final charges unsettled. We used the original
archive and kept real data local.

## What changed in the model

We kept one question per contender. How early should features interact?
How much of a row needs to evolve at each layer? How much context needs
to be read again for every query? In all cases a column pass gathers
information from labeled examples for each feature. A row pass exchanges
information across features within an example. The in-context learning
stack (ICL) uses the labeled examples to predict a new one.

| Arm | Path through the small model | Hypothesis |
|---|---|---|
| A · `tabicl` | Column → column → row → row → dense ICL | The [r0 control](../../../src/r0/modules/model/lib/tabicl.py) can do all feature mixing after learning each column. |
| B · `axial` | Column → row → column → row → dense ICL | The second [column pass](../../../src/r0/modules/model/lib/tabicl_axial.py) can use interactions discovered in the first row pass. Four pooling tokens stay on the row path. |
| C1 · `latent-row` | Column → column → two [row passes with 16 query tokens](../../../src/r0/modules/model/lib/tabicl_schedule.py) → dense ICL | Four pooling tokens and 12 extra states repeatedly read the original feature states. This reduces attention work for wide rows but can lose interactions. |
| C2 · `induced-icl` | Column → column → row → row → [compressed ICL](../../../src/r0/modules/model/lib/tabicl_schedule.py) | In the first ICL layer 512 learned slots and all queries read every labeled row. Deeper layers read only the slots. Rare events could disappear in compression. |

We adapted ideas from [TabICLv2](https://arxiv.org/html/2602.11139v2#S3),
[Mitra](https://arxiv.org/pdf/2510.21204#page=5),
[Kumo Tabular](https://arxiv.org/pdf/2611.23001#page=3),
[LimiX](https://arxiv.org/pdf/2509.03505#page=4),
[Perceiver](https://proceedings.mlr.press/v139/jaegle21a.html) and
[Set Transformer](https://proceedings.mlr.press/v97/lee19d.html).
See the [paper review](../../research/0035-tabular-architecture-evidence.md)
for the distinctions. For example, interleaving is the factor we took
from dual-axis models. Changing cell embeddings, using a retrieval index,
adding ensembles or changing depth in the same experiment would obscure
that effect. These are r0 implementations trained from scratch.

### Keep the shared path identical

All arms retain r0's context-derived input ranks, cyclic shifts (1, 2, 4),
early and late label embeddings, 32 inducing states per column, rotary
feature coordinates, four final pooling tokens, four ICL blocks and
query-dependent attention scaling. Width is 48, with four heads and two
blocks per grid axis. We trained separate classification and regression
networks. Classification uses ten logits with cross entropy. Regression
uses the mean pinball loss across 999 quantiles, then averages those
predictions to estimate a conditional mean. Each task uses one predictor.

| Arm | Classification weights | Regression weights | Total trainable parameters |
|---|---:|---:|---:|
| A and B, each | 1,471,570 | 1,847,823 | 3,319,393 |
| C1 | 1,472,146 | 1,848,399 | 3,320,545 |
| C2 | 1,569,874 | 1,946,127 | 3,516,001 |

C1 adds 12 × 48 parameters to each specialist. C2 adds 512 × 192.
They share depth and training exposure with A. Their parameter counts and
executed work differ. This is the small screen specified in the [plan](plan.md).

The model-level [isolation tests](../../../tests/model/test_architecture35.py)
change other queries and tables, test gradients and compare tiled execution
with direct predictions. Keys in the column aggregation and ICL come from
the labeled context or its summaries. For C1, extra states have negative
rotary positions. The original four summary tokens and feature keys keep
their coordinates. This corrected a shift caught in the [early review](review.md).
The [bundle format](../../../src/r0/modules/model/lib/tabicl_bundle.py)
preserves the layout when saving and loading a predictor.

## How to reproduce a fair comparison

1. **Freeze the data first.** Use the [corrected second draw](../issue367/tabicl/context-replay.md)
   of `g35-native-b1-h0-m6`. The 10,000 synthetic training tables include
   9,351 graph-based and 649 Equal-weight tables. There are 3,334 binary,
   3,333 multiclass and 3,333 regression tasks. Width ranges from 2 to
   192 with median 29. Only 861 tables exceed 64 columns. The real data
   stay local and never enter a training packet.
2. **Replay the schedule.** A complete pass visits each table once.
   Each view gives 768 labeled rows and 256 queries. A step uses four
   views, with the original grouping, widths and class orders. A mixed
   step can update both networks. Each network averages its active views,
   clips the gradient norm at 10 and skips absent steps. The
   [preflight](preflight.txt) matched 64 views, their losses, 96 earlier
   development errors and the earlier interval. The
   [reproduction guide](reproduce.md) pins the inputs and commands.
3. **Prove the learner works before ranking.** Apply the
   [stability rule](repair-plan.md) to binary, multiclass and regression
   separately. Require a gain over a constant, an error increase when
   context labels are shuffled and predictions that vary across queries.
   The final checks use 48 additional disjoint windows from familiar
   functions. They test conditional behavior. Transfer requires a
   separate evaluation.
4. **Restart all four layouts.** Use seeds 36701 and 36702, no warm
   starts, two full passes and 5,000 optimizer updates. Each cell has
   20,000 training views from 10,000 distinct tasks. Save exact opening,
   midpoint and final weights. Check the shared tensors across every arm
   and match checkpoint fingerprints against the GPU log. Use the same
   full FP32 Muon optimizer, 0.9 momentum, 0.01 decay, peak 0.0008 after
   50 steps and cosine decay to 1e-7. The [optimizer](../../../scripts/mixture367/tabicl_optimization.py)
   also updates vectors and combines QKV for each attention block.
5. **Score only on the fixed development panel.** Compare all
   [48 local splits](reproduce.md) in FP32.
   Save the untrained model and midpoint to diagnose learning. Only the
   final model enters the decision. Recompute the saved query reductions
   against private query identities and truth. No real data, private
   predictions, checkpoints or row identifiers are committed.

Each checkpoint covers 40,837 query rows in 48 datasets. Context size
ranges from 448 to 3,072. Feature count ranges from 4 to 212. There
are 33 datasets with categorical variables, 11 with missing values and
only seven with more than 64 features. The 16 imbalanced binary datasets
have a minority share below 20% in the context. Slices overlap.

### Why the first screen was discarded

Seven of eight original regressors collapsed. The first control's
pinball loss fell, yet its prediction spread was less than 0.000004
of the target spread on the synthetic diagnostic. Shuffling context
labels barely changed its RMSE. One interleaved model learned regression
and the other seed failed. The [diagnostic record](diagnostic/README.md)
retains both. We excluded all original results from selection and
registered a [common repair](repair-plan.md) before training again.

The [repair pilot](small/pilot.json) used the same control and first
1,500 updates with the same four views per update. Each row below is
the mean standardized error on 24 synthetic regression tables. The
context-only mean scored 0.9569. Spread is the median across those tables.

| Recipe | Correct labels | Shuffled labels | Spread | Passed all three tasks |
|---|---:|---:|---:|---|
| #367 full FP32 Muon and cosine schedule | 0.6792 | 0.9673 | 0.6741 | Yes |
| Fused AdamW with smaller residual weights at initialization | 0.9572 | 0.9572 | 0.0005 | No |

This comparison established a usable recipe for the control. Optimizer,
initialization and learning rate schedules were not independently varied.
We cannot attribute the original collapse to AdamW alone. The
[launcher](../../../scripts/architecture35/launch.py) refuses paid
submissions of the failed recipe. It remains readable for historical
replay. A failed final check on any arm or seed prevents a new
[comparison](../../../scripts/architecture35/report.py).

![Same-table label intervention on the original and repaired models](intervention.svg)

The figure repeats the [same diagnostic rows](small/intervention.csv)
on the final models to make the failure visible. The separate
[GPU confirmation](small/confirmation.json) and
[CPU FP32 replay](small/cpu-confirmation.json) use a different sample.
Both must pass for every cell. Each check has 12 binary, 12 multiclass
and 24 regression tables. The [loss history](small/losses.csv) averages
each active specialist over 500-update windows. The [spread table](small/spread.csv)
also records how many real datasets fall below 0.001. That descriptive
threshold was added after the original failure and never selects a model.

## Capacity and measured work

The [capacity matrix](small/hardware.csv) used one synthetic tensor table
at a time on the same A100 SXM4 80 GB. We measured both heads, 512 active
features and 75% context at each height. Per head we warmed up, then timed
three updates and three inference calls. Each cell below shows the mean
of the two heads for latency and utilization and the larger allocated
peak in GiB. See [the survey](small/survey.json) for the operator counts.

| Layout | Rows | Train, ms | Predict, ms | Train peak | Predict peak | MFU |
|---|---:|---:|---:|---:|---:|---:|
| A | 4,096 | 376 | 97 | 1.40 | 0.80 | 1.38% |
| B | 4,096 | 450 | 99 | 2.36 | 1.93 | 1.18% |
| C1 | 4,096 | 384 | 86 | 1.35 | 0.80 | 0.73% |
| C2 | 4,096 | 377 | 95 | 1.40 | 0.80 | 1.30% |
| A | 10,240 | 847 | 227 | 3.33 | 1.98 | 1.67% |
| B | 10,240 | 869 | 236 | 5.83 | 4.81 | 1.62% |
| C1 | 10,240 | 714 | 196 | 3.33 | 1.98 | 1.11% |
| C2 | 10,240 | 844 | 226 | 3.33 | 1.98 | 1.46% |

C1 used about 16% less training time at the larger shape in this short
test. It also executes fewer matrix operations, so its MFU fell. In
particular, the first row block at width 512 uses 16 × 528 attention
pairs per row and head instead of 516 × 516. B carries the grid between
axes and has the highest peak. Timing differences of a few milliseconds
need a longer repeated test.

Each model uses BF16 autocast with FP32 master parameters, normalization,
query scaling and loss. We verified Flash SDPA and compiled forward and
backward operations on the nonfinal row blocks. The original matrix
used fused AdamW. The new one checked the Muon profiler region and
batched matrix multiplies. We estimate MFU as three times executed
forward matrix FLOPs per second divided by 312 TFLOP/s. The
[counter](../../../scripts/architecture35/compute.py) omits recomputation.
All arms miss both 30% and 50% utilization. The one-table measurement
answers a capacity question. The training stream uses narrower cached
views and a mixture of PCIe and SXM4 workers. Neither measurement
establishes live feeder wait or throughput at production width.

The direct classification head supports up to ten classes. There is no
25,000- or 60,000-row accuracy claim here. The 4,096- and 10,240-row
capacity tensors contain random data and never supply a saved model.

## Follow-up to the small comparison

1. **Keep the reference stable.** Continue with the restored training
   recipe and the existing label and query checks. Track imbalanced
   classification separately from regression collapse.
2. **Check A, B and C1 at a second width.** The separately funded
   [medium runs](medium/README.md) repeat all three on paired seeds.
   The [#368](https://github.com/Avistian/r0/issues/368) scaling question
   still needs matched accelerator variants and representative batching.
3. **Test interactions before extrapolating.** A second eligible prior
   crossed with the reference and a finalist would separate a property of
   this particular draw from a reproducible architecture advantage.
   Keep the held-out reporting panel out of selection. The private
   checkpoints, query outputs and their [fingerprints](small/identities.csv)
   are available locally for paired follow-up.

This screen addresses the three attention changes in
[#35](https://github.com/Avistian/r0/issues/35) conditional on one
frozen mixture. Further factorial and scale checks remain open. No
TabPFN score was measured. The [historical TabICLv2 reference](../issue367/tabicl/released.md)
was a separate experiment. We make no equivalence claim to a released
foundation model.
