# Does learning the similarity between rows help Native?

**Yes.** Learning a weight for each column reduced error by about 21% on
additional synthetic tables. A four-block transformer gave similar results.
The smaller feature model is the best starting point for the next local
experiment. Neither model consistently beats boosted trees on the development
panel. This study leaves the paid workflow, v2 profile and budget guards intact.

## Why v2 behaved like the fixed kernel

The Native v2 checkpoint at step 2,500 scored 0.294434 mean classification
Brier on the matched panel. Removing its learned correction gave 0.294451.
To locate the loss of variation, we recorded activations on the same 12 narrow
synthetic training tables at steps 0 and 2,500. Each task contributes four
tables with at most 16 active features and 64 query rows. These measurements
describe the mechanism on training examples only.

| Task | Step | Before ICL | After block 4 | After block 12 | Correction SD |
|---|---:|---:|---:|---:|---:|
| Binary | 0 | 0.241 | 0.164 | 0.125 | 0.000974 |
| Binary | 2,500 | 0.098 | 0.025 | 0.013 | 0.000121 |
| Multiclass | 0 | 0.237 | 0.161 | 0.123 | 0.001616 |
| Multiclass | 2,500 | 0.083 | 0.022 | 0.011 | 0.000080 |
| Regression | 0 | 0.252 | 0.195 | 0.148 | 0.001091 |
| Regression | 2,500 | 0.125 | 0.051 | 0.033 | 0.004861 |

Each entry is the median across tables. Spread is the root mean across
channels of the variance across queries after row normalization. Correction SD
uses centered class logits or the standardized median regression residual.
By step 2,500 the classification branch gave nearly the same correction to
every query. The regression correction grew. This probe cannot isolate depth
from the effects of pooling, training objective or optimization.

## Local comparison

All candidates start at the v2 kernel with zero correction. A single
temperature rescales all distances. The feature model uses a shared MLP
to predict positive column weights from labeled context statistics, including
linear, squared and sign associations with targets. The transformer adds four
width-32, four-head attention blocks **across columns**. Both keep every
query's cell values in the final similarity calculation. Attention over the
3,072 labeled rows supplies class probabilities or a point regression
estimate. No quantile predictions are learned.

For each seed we drew 1,536 tables from blocks 86–95 of the pinned Native
pool. Candidates within a seed received identical batches. Seeds changed
initialization and the sample and order of training tables. We trained for
384 AdamW updates (batch 4, learning rate 0.003, gradient norm cap 1) using
the first 64 queries per table. Training minimized summed class Brier or
squared error standardized by the context target scale.

Blocks 96–99 stayed out of training. Both seeds saw the same 384 screening
tables (52 binary, 203 multiclass, 129 regression, first 128 queries) and 256
additional tables from those blocks (21, 133, 102 respectively, all 1,024
queries). We reused saved weights without further training.

For each task we report one minus the ratio of mean candidate loss to mean
kernel loss. Each table counts once. Loss is Brier for classification and
context-standardized RMSE for regression. The macro gain averages the three
relative gains. To qualify, a candidate needs at least 20 tables per task,
positive gain on every task and at least 5% macro gain for **both** seeds on
**both** sets. A pass permits further local study only.

| Candidate | Seed | Screen macro | Additional macro | Binary | Multiclass | Regression | Wins on additional tables |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temperature | 36701 | 5.13% | 6.35% | 9.14% | 3.62% | 6.29% | 187/256 |
| Temperature | 36702 | 5.14% | 6.38% | 9.19% | 3.61% | 6.33% | 185/256 |
| Feature | 36701 | 19.88% | 21.44% | 23.78% | 20.45% | 20.09% | 230/256 |
| Feature | 36702 | 19.59% | 21.35% | 23.87% | 20.14% | 20.04% | 237/256 |
| Transformer | 36701 | 20.47% | 21.56% | 23.83% | 20.82% | 20.02% | 234/256 |
| Transformer | 36702 | 20.13% | 20.45% | 21.79% | 19.30% | 20.26% | 223/256 |

The task columns refer to the additional tables. The feature model has 322 trainable
parameters and the transformer has 34,754. The small gap between them
changes sign between seeds. These runs
support learning feature relevance. They give little evidence for adding
self-attention between features.

## Transfer to the development panel

All 48 datasets were evaluated locally. The v2 reference provided paired
scores for 41. Six datasets exceeded the tree category limit and one had a
nonpositive denominator. The table below uses only matched splits. Brier is
the mean over 30 classification datasets (lower is better). RMSE gain is the
median relative reduction from v2 across 11 regression datasets. Wins count
strict improvements across the 41 datasets.

| Model | Seed | Brier | RMSE gain | Wins vs v2 | Wins vs trees |
|---|---:|---:|---:|---:|---:|
| Fixed kernel | — | 0.294451 | 0.02% | 24 | 4 |
| Native v2 | 36701 | 0.294434 | — | — | 4 |
| Temperature | 36701 | 0.278087 | 8.32% | 37 | 5 |
| Temperature | 36702 | 0.277908 | 8.43% | 37 | 5 |
| Feature | 36701 | 0.245489 | 24.77% | 34 | 3 |
| Feature | 36702 | 0.249528 | 23.86% | 35 | 5 |
| Transformer | 36701 | 0.245747 | 24.08% | 35 | 5 |
| Transformer | 36702 | 0.245915 | 23.89% | 32 | 4 |
| Boosted trees | — | 0.200800 | 44.15% | 37 | — |

In a direct comparison, the transformer beat the feature model on 19 of 41
datasets with seed 36701 and 16 of 41 with seed 36702.

The development panel was previously inspected. These are exploratory
comparisons with no real-data training, no change to formal scoring and no
claim of generalization to an untouched real test set.

## Reproduce from local artifacts

Use the project environment with the pinned Native S1 pool in `POOL`, the
completed v2 Native run directory in `RUN` (including checkpoints and
`score-2500.json`), and the existing TabArena cache in `TABLES`. Choose a
fresh directory for `OUT`. From the repository root run

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$OUT"
python -m mixture367.residual_probe --pool "$POOL" --run "$RUN" --out "$OUT/probe.json"
python -m mixture367.similarity_screen --pool "$POOL" --out "$OUT/screen"
python -m mixture367.similarity_confirm --pool "$POOL" --screen "$OUT/screen" --out "$OUT/confirm.json"
python -m mixture367.similarity_replay --screen "$OUT/screen" --reference "$RUN/score-2500.json" \
    --tables "$TABLES" --out "$OUT/replay.json"
```

The screen writes table IDs, losses, weights and fingerprints. Confirmation
checks the original splits and weights before evaluating the additional
tables. Inspect `confirm.json` for the final candidate list and
`replay.json` under `paired_comparison` for the real-data comparison.
