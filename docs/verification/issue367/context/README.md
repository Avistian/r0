# A trainable in-context predictor for mixed tables

The joint model learns from synthetic tasks. At inference it receives the
labeled rows of a new table and predicts the unlabeled rows without updating
its weights. One set of weights handles binary and multiclass probabilities
and point regression. It is an experimental model with explicit statistical
features, grouped attention and a single feature self-attention layer.

## Try a new table

From the repository root, activate the project environment and set
`WEIGHTS` to an exported `joint.npz` file. No training pool, optimizer
state or development datasets are needed for prediction.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
python -m mixture367.context_predict --weights "$WEIGHTS" \
    --input docs/verification/issue367/context/example.json
```

The [example](example.json) specifies column types, context rows, their
labels, class order and query rows. Probability columns follow the declared
class order. Use string labels and two or more classes for classification.
For regression omit `classes` and supply numeric targets. JSON supports
`continuous`, `binary`, `count` and `categorical` columns. Use strings for
categories and `null` for missing values. Use the Python model directly with
a validated `PredictorView` for ordinal columns or timestamps.

```python
from pathlib import Path
from mixture367.context_predict import predict, restore

net = restore(Path("joint.npz"))
result = predict(
    net,
    kinds=["continuous"],
    context=[[0], [1], [2]],
    targets=[1.0, 3.0, 5.0],
    queries=[[0.4], [1.7]],
)
print(result["predictions"])
```

The context determines normalization, target scale, category vocabulary
and label associations. Prediction order follows query order. Each query
uses only its own values and the context. The regressor averages context
targets, so it cannot extrapolate beyond their range. The packer retains
up to 32 categories per column. Other observed categories share a rare
code and previously unseen ones share an unknown code. The categorical
interaction statistic contrasts the most frequent category with the rest.
The largest supported shapes in the packer have not been qualified for
this architecture.

## Pretrain and resume

Use the existing pinned Native S1 pool as `POOL`. The loader checks the
publication, inventory and each consumed artifact. Choose a new output
directory. The larger experiment used the following CPU command with each
of seeds 36701 and 36702.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
seed=36701
root=outputs/issue367-context
python -m mixture367.context_train --pool "$POOL" --seed "$seed" \
    --out "$root/full-$seed" --models joint --tables 7128 \
    --width 48 --queries 128 --lr 0.0015
```

Use the same arguments with `--resume` after interruption. Training saves
the model and AdamW state atomically after update 1, every 32 updates and
at completion. It checks the ordered table IDs and training configuration
before resuming. Each update uses four equally weighted tables and clips
gradient norm at one. Loss is summed class Brier or context-standardized
MSE. Progress reports mean training loss since the previous report, time
and, on CUDA, peak allocated memory. The default is CPU. The CUDA path is
unverified. Step zero and final evaluation use the same 384 tables and
first 128 queries. `initial.json`, `screen.json` and `checkpoint.pt` remain
local. The CLI exports inference-only weights for each trained model.
The inference reader uses pickle-free NPZ and verifies tensor fingerprints.
Use only trusted local checkpoints.

## What the transformer learns

1. **Query** estimates a different weight per feature and query from
   context label associations, local support and cell values. Continuous
   cells contribute squared distance and encoded categorical cells use
   equality.
2. **Cell** learns the mixture of raw, saturated, thresholded and missingness
   comparisons for each query cell. A matrix product computes weighted
   distances without creating a query-by-context-by-column tensor.
3. **Axial** attends down each column using label summaries for groups of
   similar values. A learned bandwidth controls the attention. Group counts
   preserve the mass of repeated keys. The resulting query tokens attend
   across features with a bias from context label associations. The
   original cell comparisons still reach the final attention over rows.
4. **Joint** gives pair evidence a direct path to row attention. It measures
   how products of centered feature indicators predict centered labels.
   For each feature it uses the strongest partner, averages ties, and
   conditions the match strength on the query and the direction of the
   association. The learned numeric and categorical scales control this
   extra contribution.

All variants apply softmax over context rows to predict from labels. There
is no separate output correction. The joint model has a built-in interaction
prior, so step-zero performance and the improvement from training are
separate measurements. The controlled tasks were used during design.

## Reproduce the comparison

The small runs used 1,536 Native tables per seed, 64 queries, 384 updates,
width 24 and learning rate 0.003. Use `BASELINE` for the
[earlier feature screen](../similarity/README.md) directory containing
`summary.json` and the saved models. Use the same seeds in both studies.

```bash
for seed in 36701 36702
do
    python -m mixture367.context_train --pool "$POOL" --seed "$seed" \
        --out "$root/$seed" --models query cell axial
    python -m mixture367.context_train --pool "$POOL" --seed "$seed" \
        --out "$root/joint-$seed" --models joint
    python -m mixture367.context_check --pool "$POOL" --seed "$seed" \
        --root "$root" --baseline "$BASELINE"
done
```

The comparison rechecks the weights, seed, training table order and screen
for each candidate. On a new set of 384 tables it requires a macro gain
of at least 5% over the fixed kernel and an improvement over the feature
baseline for each task. Compare the results across both seeds. The five
binary diagnostic tasks each average Brier over 12 independently drawn
tables with shuffled columns, 1,024 context rows and 128 queries.

To validate each larger model, run the following for each seed. The second
command optionally replays the previously inspected development panel with
the local v2 reference file and the existing TabArena cache.

```bash
python -m mixture367.context_validate --pool "$POOL" --baseline "$BASELINE" \
    --folder "$root/full-$seed"
python -m mixture367.context_validate --pool "$POOL" --baseline "$BASELINE" \
    --folder "$root/full-$seed" --reference "$RUN/score-2500.json" --tables "$TABLES"
```

Blocks 86–95 supply training data. Blocks 96–99 supply evaluation tables,
shuffled with seed 367. The screen takes positions 0–383, the earlier
feature confirmation 384–639, the four-way comparison 640–1023, and the
larger model validation 1024–1407. The last two use all 1,024 queries.
All Native evaluations use 3,072 context rows. Each task gain equals one
minus the ratio of mean table losses. The macro gain averages binary Brier,
multiclass Brier and context-standardized regression RMSE gains equally.
Validation also requires a 5% macro gain and positive gain for each task
over the same model at initialization. Validation cannot authorize a paid run.

## Local results

On the first set of 384 new Native tables (30 binary, 223 multiclass, 131
regression), all four architectures improved over the matched feature model
for every task and both seeds. The joint model had the highest macro gain
on both seeds. Columns in each pair follow seed order 36701, 36702.

| Architecture | Parameters | Gain vs kernel | Gain vs feature |
|---|---:|---:|---:|
| Query | 337 | 26.95%, 27.14% | 3.94%, 5.33% |
| Cell | 412 | 27.36%, 27.10% | 4.48%, 5.27% |
| Axial | 2,886 | 27.58%, 26.50% | 4.76%, 4.50% |
| Joint | 2,888 | 28.11%, 27.49% | 5.46%, 5.78% |

The joint model reduces error on interactions where a feature in isolation
gives little information about the label. The table shows average Brier
over the two seeds on the five diagnostic tasks. Lower is better.

| Diagnostic | Feature | Axial | Joint |
|---|---:|---:|---:|
| XOR with distracting columns | 0.4692 | 0.3543 | <0.0001 |
| Conditional feature relevance | 0.2732 | 0.2120 | 0.0388 |
| One useful feature among 32 | 0.1326 | 0.0193 | 0.0258 |
| Nonlinear threshold | 0.3181 | 0.0508 | 0.0436 |
| Categorical equality | 0.4342 | 0.4120 | 0.0036 |

With width 48, 10,376 parameters and 1,782 updates on the 7,128 training
tables, both seeds passed on a further 384 tables (37 binary, 212 multiclass,
135 regression). The training and validation table identities are disjoint.
The 322-parameter baseline used 1,536 training tables. The step-zero
comparison isolates learning under the larger configuration.

| Seed | Gain vs kernel | Gain vs feature | Gain vs step zero | Wins vs step zero |
|---|---:|---:|---:|---:|
| 36701 | 27.67% | 8.16% | 18.91% | 348/384 |
| 36702 | 26.63% | 7.63% | 17.54% | 343/384 |

### Development transfer

We replayed all 48 development datasets. The table uses the 41 datasets
with matching v2 scores, source hashes and split hashes. The tree comparison
excluded six category-limit refusals and one nonpositive denominator.
Classification Brier averages 30 datasets. Regression gain is the median
relative RMSE reduction from v2 across 11 datasets. A win is strictly lower
loss for a dataset.

| Model | Initial Brier | Trained Brier | Regression gain | Wins vs v2 | Wins vs trees |
|---|---:|---:|---:|---:|---:|
| Native v2 | 0.294557 | 0.294434 | — | — | 4 |
| Joint 24, seed 36701 | 0.236334 | 0.221512 | 28.74% | 35 | 7 |
| Joint 24, seed 36702 | 0.236268 | 0.235157 | 29.76% | 34 | 5 |
| Joint 48, seed 36701 | 0.236438 | 0.240263 | 28.23% | 33 | 6 |
| Joint 48, seed 36702 | 0.236249 | 0.231068 | 27.43% | 34 | 8 |
| Four-model average | 0.236290 | 0.224192 | 30.34% | 35 | 8 |
| Boosted trees | — | 0.200800 | 44.15% | 37 | — |

The larger model's classification score worsened after training for seed
36701. To check sensitivity to initialization we also averaged probabilities
or regression predictions equally across the four joint models, and repeated
the calculation with the four corresponding initializations. This comparison
was added after inspecting the individual results. No real-data labels were
used for training or to fit averaging weights.

Training improved the average on 13 of 24 binary, 5 of 6 multiclass and
11 of 11 regression datasets relative to initialization. Mean binary Brier
fell from 0.231909 to 0.224618 and multiclass Brier from 0.253815 to 0.222487.
The median regression RMSE reduction from initialization was 11.24%.
Most of the improvement over v2 in classification was already present at
initialization. Binary transfer remains inconsistent. Boosted trees won
33 of 41 comparisons with the average. This panel is development evidence
only. We have no untouched real-data evaluation or direct TabICLv2 comparison.

For the average, first run the development command for both sizes and
both seeds (folders `joint-36701`, `joint-36702`, `full-36701`, `full-36702`).
Then use

```bash
python -m mixture367.context_validate --ensemble --folder "$root" \
    --reference "$RUN/score-2500.json" --tables "$TABLES"
python -m mixture367.context_predict --weights "$root"/{joint,full}-3670{1,2}/joint.npz \
    --input docs/verification/issue367/context/example.json
```

The two 48-wide models from this run have the following weight fingerprints.

| Seed | SHA-256 over named tensors |
|---|---|
| 36701 | `6f1dab2a11cd151c764b352717243fc1f10994d4b9fdbd572e1d4feb905a820d` |
| 36702 | `c0ba35b33b65ba3c5b1caa10e8ae3c5fc2179cbbc64ca7ab3716d6b2ea2e8c7d` |
