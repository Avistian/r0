# TabICLv2 architecture in r0

Start with the [decision across six recipes](matched-results.md).
The search challenger led both seeds on the 48 development datasets.
Native-heavy remains a close alternative. The [context replay](context-replay.md)
checks dependence on the synthetic draw. The
[training repeat](context-replay.md#did-the-selected-recipe-survive-the-corrected-draw)
scored 0.34911 on the same development panel. The [teaching guide](teaching.md)
reproduces the decision without GPU access or private datasets.

Two follow-ups keep this mixture fixed. The [single-view
study](single-views.md) tests three input transformations on the
same weights. The [training plan](context-training-plan.md) pairs
the same query rows with different amounts of labeled context.

The [first source comparison](source-results.md) covers six training
runs on three mixtures. The [10,000-step control](window-results.md)
compares the original four-source run with released TabICLv2.
The [shorter learning curves](from-scratch.md) track early progress.
The [training input audit](task-mix.md) counts the actual binary,
multiclass, regression and explicitly categorical examples. The
[generator replay](origins.md) recovers categories stored as numbers.
The [new synthetic graphs](typed-graph.md) request binary targets and
categorical nodes directly and test whether the categories are informative.
The [new training pool](graph-training.md) specifies how to build a
10,000-table draw and train the same learner on those inputs. The
[diversity check](graph-diversity.md) counts distinct labeled inputs.
The [coverage replay](coverage-replay.md) verifies the earlier 32
synthetic reference panels and measures the training inputs again.
The [supplemental generator](coverage-supplement.md) requests missing
values, rare classes, wider and narrower inputs, and harder regression.
The [source preparation](matched-inputs.md) measures actual coverage,
restores feature types and prepares paired missing-value variants.
The [synthetic search](matched-search.md) scores 72 candidate mixtures
and chooses one additional challenger before opening the new scores.
The [choice and physical indexes](matched-selection.md) record the
exact compositions and the sensitivity of the search ranking.
The [training input audit](matched-publication.md) checks all 160,000
views, the four archives and the eight seed-specific training schedules.
The [coverage checks](matched-coverage.md) distinguish historical
synthetic coverage from matches to real context features.
The [graph-only results](graph-results.md) compare both seeds with
the original control and explain what happened to minority recall.
The [matched comparison](matched-plan.md) fixes the task, class count
and optimizer exposure at every step before comparing source shares.
The [paired training reader](paired-stream.md) reconstructs the exact
four-table updates for reuse when comparing architectures. The
[first batch exercise](batch-exercise.md) follows all four synthetic
tables through their four visits and scores predictions with the
query targets stored separately. The [loss exercise](training-weights.md)
shows why the graph fraction differs across tasks and how the four
examples contribute to the two predictors. The
[reference comparison](reference-gap.md) asks how far even a hindsight
choice among the same runs could go on the development panel.
The [task breakdown](task-inputs.md) shows which classification and
regression tasks contain categories, missing values or wide inputs.
The [binary transfer check](binary-transfer.md) separates performance
on the two classes where explicit categories and imbalance coincide.
The [single-feature check](binary-signal.md) tests how often a single
threshold or category split predicts a binary label.
The [coverage comparison](transfer-width.md) measures the share of the
development gap on complete datasets with at most 64 features.
The [label audit](label-order.md) checks the order of generated classes.
The [prediction check](order-study.md) tests the sensitivity of the
trained models to renaming the classes and reordering features.
The [vocabulary test](vocabulary.md) checks pooling on real tables
and controlled category lookups.
The [input experiments](task-results.md) compare changes to the task mix
and feature encoding on the same examples.
The [early controls](early-controls.md) separate the effects of shortcut
removal, the representation and using separate predictors.
The [missingness check](missing-flags.md) tests explicit indicator
columns against a shuffled placebo on the same queries.
The [released checkpoint comparison](released.md) checks the local implementation.
The [synthetic controls](control-panels.md) compare how the fresh and
released models handle noisy tasks, shorter context and shuffled labels.
The [length check](length-feature.md) isolates the learned attention
scale. The [real input checks](feature-use.md) hold queries fixed while
changing the categorical information or the number of labeled rows.
The paper-size experiments use two separate predictors and the v2 layout.
The [smaller model](second-scale.md) uses that layout on CPU.
The earlier experiments below used a shared backbone unless specified.

## Inspect the evidence offline

The [teaching guide](teaching.md) includes the offline course reader,
an assignment to select one of 72 recipes and a replay of 18 predictions.

### Inspect the earlier model comparisons

From the repository root, run the following command with a fresh output path.
The report uses only the aggregate JSON files committed in this directory.

```sh
python docs/verification/issue367/tabicl/review_model.py --stop 10000 --out mixture-review.html
```

Open the file locally. Choose a training schedule and task to compare the
two seeds at matching steps. Expand the error table for accuracy, Brier
score, log loss and regression interval coverage. At 10,000 updates the
mixture comparison shows each seed, the changes on real development
data, scores on 192 independent synthetic tables and a breakdown for
11 imbalanced binary datasets with categories. The input tables separate
category markers seen by the loader from the features originally generated
as categories. The final section lists the checksums of the inputs.

This is a clean-room implementation of the three-stage transformer in
[Qu et al., TabICLv2, §3 and Appendix A](https://arxiv.org/html/2602.11139v1#S3).
The [paper](https://proceedings.mlr.press/v306/qu26a.html) describes separate
classification and regression models. The default local experiment uses
one shared transformer, two task-specific sets of target embeddings and two
output heads. Only the relevant head runs on each table. No votes, fixed
distance prediction, feature-importance formula or residual prediction path
participate in inference.

See [scaling and mixture checks](scaling.md) for two intermediate sizes,
four-source replay, context-label controls and long-row CPU measurements.

The [initialization experiments](optimization.md) follow the 1.93M
model through 768 updates and check a candidate on 320 additional
synthetic validation tables.

The [two-seed repeat](replication.md) checks the initialization at two
sizes, doubles training exposure and exercises full 4,096-row inputs.
It also records the Equal-weight vocabulary correction and a 512-feature
CPU training step with `--checkpoint-activations`.

The [context-length study](context-study.md) checks the longer training
stage at fixed query count. The [training distribution study](observations.md)
measures categorical coverage and tests a new generator. The
[balanced evaluation](evaluation-mix.md) diagnoses lookup, irrelevant
columns, high cardinality, missingness and distribution shifts. See the
[reproduction guide](replay.md) for the offline schedules and GPU probe.

## Architecture

| Component | Paper dimensions | CPU pilot |
|---|---:|---:|
| Cell width | 128 | 16 |
| Heads | 8 | 2 |
| Inducing vectors per column block | 128 | 8 |
| Column blocks | 3 | 1 |
| Row blocks | 3 | 1 |
| CLS tokens | 4 | 4 |
| Row embedding width | 512 | 64 |
| In-context blocks | 12 | 2 |
| Hidden width in each QASSMax MLP | 64 | 64 |
| Classification logits | 10 | 10 |
| Regression quantiles | 999 | 999 |
| Shared parameters | 29,102,177 | 241,017 |

The [implementation](../../../../src/r0/modules/model/lib/tabicl.py)
projects overlapping triples of columns at circular offsets 1, 2 and 4
in the v2 layout. The earlier layout uses 0, 1 and 3.
Only context cells receive target embeddings. Each column's inducing
vectors read the labeled context, then both context and query cells read
those summaries. The row transformer uses rotary positions along the
feature sequence. Concatenating four normalized CLS vectors gives one row
embedding. A second target embedding enters context rows. Each in-context
block uses only context keys and values, so adding another query cannot
alter a prediction.

[Attention](../../../../src/r0/modules/model/lib/tabicl_attention.py)
uses pre-layer normalization, GELU, residual connections and a feedforward
expansion of two. QASSMax scales queries in the inducing aggregation and
in-context attention. One network takes the log of the visible key count,
another modulates its output using the projected query. The query gate
starts with zero final weights and bias, and the length scale starts near
one. The head uses a two-layer MLP. A test zeros its final projection and
checks that the classifier becomes uniform.

The direct head accepts 2–10 classes. [The v2 training loss](../../../../scripts/mixture367/tabicl_specialists.py)
uses cross-entropy on all ten logits. Inference limits the softmax to
declared classes. Regression averages pinball losses on the original
unsorted channels at levels 0.001 through 0.999. The earlier shared
training loop uses cross-entropy on declared classes and divides summed
pinball loss by 999. Point estimates average all decoded quantiles. The public
quantiles are sorted. The implementation omits many-class ensembling and
tail extrapolation. These are point and quantile predictions without
calibration guarantees.

The typed r0 packer uses context-only statistics, frequency-ranked retained
categories and a neutral value for missing, rare and unseen categories. The
implementation clips standardized inputs to ±10 and uses RoPE base
100,000 with the v2 layout and 10,000 with the earlier layout.
The task-specific regression model uses bias-free layer normalization.
The shared model retains normalization biases. These details, the CPU
profile, Native training schedule and AdamW optimizer describe the earlier
experiments. The new runs use separate predictors and the Muon training
recipe. Every training run starts from fresh local parameters or resumes
its own saved state. [The isolated reference](released.md) uses released
weights for inference only.

## Use a task-specific predictor

Pass the directory containing the two exported NPZ files to load only
the requested task. For the paper-size classifier this works for both
binary and multiclass inputs. See the [offline examples](offline.md).
The [archive builder](package_predictor.py) checks the training checkpoint,
exported weights and run condition and includes three synthetic examples.
Set `RUN` to a completed local export. Match `CONDITION` to that run.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
doc=docs/verification/issue367/tabicl
python -m mixture367.tabicl_predict --weights "$RUN" --input "$doc/example.json"
python "$doc/package_predictor.py" --condition "$CONDITION" --run "$RUN" \
  --out "outputs/$CONDITION.zip"
```

## Use an earlier shared checkpoint

In a project environment, run from the repository root with `RUN` set to the
training output directory. Inference uses only the single NPZ artifact.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python -m mixture367.tabicl_predict --weights "$RUN/inference.npz" \
    --input docs/verification/issue367/tabicl/example.json
```

The [example](example.json) is a typed predictor view. For multiclass supply
a vocabulary of 3–10 strings and set `task_type` to `multiclass`. For
regression supply numeric context targets, `"classes": []` and
`"class_provenance": null`. Use `--quantiles` to include regression quantiles
at all available levels. In Python the direct API is

```python
from pathlib import Path

import torch

from r0.modules import model

net = model.load_tabicl(Path("inference.npz"))
view = model.load_predictor_view(Path("example.json"))
with torch.inference_mode():
    output = net(view)
print(output.query_ids, output.values)
```

## Train and verify

Use a fresh `RUN` directory and the existing pinned Native S1 pool as `POOL`.
The loader checks the publication and the SHA-256 of every consumed table.
Only blocks 86–95 supply training data. The held-out blocks 96–99 supply
step-zero, checkpoint and transfer evaluations. The context sample includes
one occurrence per observed class and fills remaining positions in source
order. It retains source order and uses no query targets to select rows.
A compact episode with 96 context rows and 32 queries keeps CPU runs small.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m mixture367.tabicl_train --pool "$POOL" --out "$RUN" \
    --profile cpu --task shared --seed 36701 --batch 4 --steps 1782 \
    --interval 512 --validation 256 --context 96 --queries 32 --lr 0.001
python -m mixture367.tabicl_eval --run "$RUN" --pool "$POOL" \
    --out "$RUN/transfer.json"
```

Set `--profile paper` for full dimensions. Use `--task classification` or
`--task regression` for the separate task-specific architectures. Each choice
trains one model. Steps cycle over a deterministic seed-specific shuffle
after task filtering. Each update accumulates gradients across tables and
clips the gradient norm to one. The training log includes mean loss since
the last validation and gradient norm. CUDA runs also report peak allocation.
Use the same arguments plus `--resume` after interruption. Recovery requires
the same plan and restores weights, optimizer state and completed update
count. The dataset schedule and the model have no stochastic operations
after initialization. Checkpoint files are for trusted local recovery.
The portable inference file uses pickle-free tensors and a fingerprint.

Transfer evaluation compares the trained network with an independently
initialized copy using its original seed and a separately scored fixed
kernel. The latter is only an evaluation baseline. It uses 384 additional
tables at held-out positions 1408–1791. To include the prior development
panel, add `--tables "$TABLES" --reference "$V2/score-2500.json"` to the
evaluation command. `TABLES` must point to the existing TabArena cache
and `V2` to the saved Native v2 reference directory.

## Local verification and limitations

Both published-size task-specific configurations completed a forward pass
and backpropagation on small inputs. The 29.1M-parameter shared model
completed two AdamW updates, evaluation and weight export on CPU with
24 context and eight query rows. That is a training smoke test only.
The [first A100 probe](observations.md) used the small shared profile.
The [later runs](window-results.md) trained the paper-size predictors
from scratch for 10,000 updates. The [released predictors](released.md)
ran separately for inference. Reproducing the full pretraining budget
remains outside this experiment.

The CPU pilot used the command above with 7,128 training tables. On its
separate 384-table check with 96 context rows and 32 queries, scores were

| Task | Tables | Initialization | Update 1,782 | Fixed kernel |
|---|---:|---:|---:|---:|
| Binary Brier | 38 | 0.53869 | 0.17098 | 0.16275 |
| Multiclass Brier | 206 | 0.83803 | 0.59839 | 0.55671 |
| Standardized RMSE | 140 | 1.01874 | 0.77470 | 0.67268 |

Loss fell for all tasks. The fixed kernel still performed better on all
three. The 96-row pilot's weight fingerprint is
`37aff28fef8173aa097cf33e498564a1c830d0417c5d4a7bc8262c8e893c2ee0`.

### Continue a single network at longer context

To test the shift to larger tables we initialized a second stage from the
first stage's portable weights. A new stage resets AdamW and records the
starting weight fingerprint. Recovery within a stage keeps optimizer state
and requires the same starting artifact. The final model runs by itself.

```bash
python -m mixture367.tabicl_train --pool "$POOL" --out "$LONG" \
    --initial "$RUN/inference.npz" --seed 36702 --context 512 --queries 32 \
    --steps 256 --lr 0.0003 --interval 128 --validation 128
python -m mixture367.tabicl_eval --run "$LONG" --pool "$POOL" \
    --initial "$RUN/inference.npz" --out "$LONG/transfer.json" \
    --tables "$TABLES" --reference "$V2/score-2500.json"
python -m mixture367.tabicl_controls --weights "$LONG/inference.npz" \
    --pool "$POOL" --out "$LONG/controls.json"
```

The second stage reuses synthetic training tables with longer context and
a different shuffle. Its evaluation compares the **same 512-row inputs**
before and after this stage. The synthetic identities match the 384 earlier
check tables, so the two evaluations are dependent. Increased training,
learning rate and context length all changed. This experiment cannot
separate their effects.

| 512-row evaluation | Before stage 2 | After 256 updates | Fixed kernel |
|---|---:|---:|---:|
| Binary Brier | 0.16477 | 0.14187 | 0.14303 |
| Multiclass Brier | 0.58042 | 0.53802 | 0.49039 |
| Standardized RMSE | 0.72902 | 0.70125 | 0.59226 |

The model improved in all three groups on this comparison. The binary
margin over the kernel is small. The kernel still leads on multiclass and
regression. On the separate 128-table validation subset used during stage
two, binary Brier worsened from 0.19379 to 0.19873 over 11 binary tables.

The final weight fingerprint is
`202e046a0b50b11cb30727b46f8a8164903e276b9c07553522422166d6d143b2`.
On the label-swap check, changing only the binary context labels changed
1,165 of 1,216 class decisions across 38 held-out tables at 96 context
rows. This measures sensitivity, not accuracy. On 40 new one-dimensional
tables the model made the correct sign decision under both the original and
reversed label rules for 96.72% of classification queries and 96.41% of
regression queries. The sign rules are simple synthetic diagnostics.

### Real-table development comparison

The same weights ran on all 48 development datasets without fine-tuning.
The earlier v2 reference has comparable scores for 41, with six category
limit refusals and one excluded denominator. All 48 first-stage scores were
identical when replayed as the starting model for the second stage.
The table reports mean Brier across 30 classification datasets, median
per-table RMSE change from v2 across 11 regression datasets and strict wins
across the 41 matched datasets. Lower values are better in the error columns.

| Single model | Brier | RMSE change from v2 | Wins vs v2 | Wins vs trees |
|---|---:|---:|---:|---:|
| Random initialization | 0.60550 | +38.46% | 0 | 0 |
| After 96-row training | 0.29492 | +10.29% | 9 | 3 |
| After 512-row continuation | 0.27495 | +5.84% | 15 | 2 |
| Previous Native v2 | 0.29443 | 0% | — | 4 |
| Boosted trees | 0.20080 | −44.15% | 37 | — |

The continuation improved on its starting model on 16 of 24 binary, five
of six multiclass and nine of 11 regression datasets. The resulting model
is useful for testing neural pretraining and context learning. It remains
behind v2 on most datasets, including ten of 11 regression datasets.
The development panel had already been inspected before deciding to run
the longer-context stage. No results here establish generalization to an
unseen real panel or equivalence to pretrained TabICLv2.
