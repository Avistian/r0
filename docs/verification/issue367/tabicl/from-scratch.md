# How much does the paper-size transformer learn from scratch?

The [10,000-step follow-up](window-results.md) passes the readiness checks
on both seeds. This page records the earlier 2,500-step endpoint.

**The 2,500-step model learns on both seeds. It clears 5-NN on average
and is tied within uncertainty with a linear predictor.** On the same
48 real development datasets it trails the released TabICLv2 predictor
by 0.137 skill points. There is still a large gap to close.

[Training curves and CPU replay](paper-learning-2500.json) ·
[Paired comparisons](paper-real-2500.json) ·
[Error analysis](paper-errors-2500.json) ·
[Pilot readiness](readiness-2500.json) ·
[Training input audit](task-mix.md) · [Released model](released.md)

## What changes with more training?

The table shows task-balanced skill. Each column uses the same held-out
40,837 development queries. Every predictor gets the features and the
labeled support rows for that dataset. Only synthetic examples update
the transformer. Each score is for one prediction per query.

| Predictor | Seed A | Seed B |
|---|---:|---:|
| Initial weights | −0.1478 | −0.1685 |
| Earlier schedule, end at 896 | 0.1777 | 0.1972 |
| New schedule, snapshot at 896 | 0.2235 | 0.1954 |
| Same new schedule, end at 2,500 | 0.2960 | 0.2952 |

The cleanest estimate of learning is the change between the **last two
rows**. They share the same initialization, optimizer state through
step 896 and training trajectory. Skill improved on 43/48 and 44/48
datasets. The average gain was 0.0861 with a 95% paired interval
of [0.0631, 0.1124]. Each seed beat its own step zero on all 48 datasets.

The first 896 updates of the earlier and new schedules contain the same
synthetic sources in the same order within a seed. The learning-rate
horizon, arithmetic, activation checkpoint threshold and optimizer
implementation changed. The 896-step difference of 0.0220 has a paired
interval of [−0.0013, 0.0475]. It cannot isolate any one change.

| Predictor | Binary, 29 | Multiclass, 7 | Regression, 12 | Task mean |
|---|---:|---:|---:|---:|
| 5-NN | .0992 | .3650 | .2840 | .2494 |
| Linear | .1540 | .4773 | .2466 | .2926 |
| Fresh, 2,500 steps, seed A | .1429 | .4487 | .2964 | .2960 |
| Fresh, 2,500 steps, seed B | .1409 | .4446 | .3000 | .2952 |
| Diagnostic boosted tree | .1908 | .5570 | .3896 | .3791 |
| Released TabICLv2, single view | .2428 | .6150 | .4389 | .4323 |

For each dataset, skill is `(constant error − model error) / (constant error + model error)`.
The context-only constant scores zero. Classification uses Brier score,
regression uses RMSE. Average over datasets within each task, then over
the three tasks. The [linear and neighbor controls](paper_controls.py)
use the same context-fitted feature transformation. The neighbor predictor
uses Euclidean distance and equal weights on the five nearest rows.

For each paired interval we average the two seed differences for each
dataset, resample whole datasets within task 10,000 times and take
the 2.5th and 97.5th percentiles. This holds the observed seeds fixed.
The comparison with the linear predictor is +0.0029 [−0.0245, 0.0269].
Against 5-NN it is +0.0462 [0.0154, 0.0833]. Against the tree it is
−0.0835 [−0.1121, −0.0577]. Against released TabICLv2 it is −0.1367
[−0.1744, −0.1028]. Six development tasks required grouped tree inputs.
These are exploratory results on a repeatedly consulted development panel.
The frozen primary comparison remains unavailable. No Mitra checkpoint or
protected reporting panel enters this analysis.

## Which failures remain?

- The average binary AUC is 0.791 and 0.794, versus 0.838 for the release.
  When the context minority share is below 20%, the corresponding scores
  are 0.767, 0.772 and 0.826. The ordering of examples is part of the gap.
- On regression, the mean correlation of predictions with targets is
  0.794 and 0.796, versus 0.870. Mean prediction spread divided by target
  spread is 0.751 and 0.753, versus 0.872. The fresh models predict a
  narrower range. The [decomposition](paper_errors.py) reproduces the
  saved squared loss from each prediction vector before aggregating.
- Multiclass results have only seven datasets. On this task, which gets
  one third of the aggregate weight, both seeds trail the linear control.
  Always inspect each task when changing the class mix.

## What was trained?

Two task-specific transformers have 56,097,233 parameters in total.
Each query uses only the classification or regression predictor. The
three transformer stages model columns, rows and relationships between
rows. All weights start fresh, using seeds 36701 and 36702. Training
draws 2,500 physical tables per source from Native, History, Nine-wide
and Equal-weight, removing duplicate source identities. Each table
contributes 768 context and 256 query rows. Block 94 supplies synthetic
validation, block 95 stays reserved.

One global update groups four tables. Each predictor steps only when
its task is represented. The classification and regression optimizers
respectively stepped 2,462 and 2,114 times on A, 2,446 and 2,100 on B.
The loss uses ten logits for classification and 999 equally weighted
pinball terms for regression. The run uses BF16 autocast, a peak learning
rate of 0.0008, 1% warmup and cosine decay, and gradient clipping at 10.
The released parameters did not initialize these models.

On the balanced synthetic monitor, each source contributes eight tasks
of each type. Macro skill went from −0.0355 to 0.2867 to 0.3853 on A,
and from −0.0373 to 0.2627 to 0.3899 on B, at steps 0, 896 and 2,500.
The [CPU replay](verify_capacity.py) checks all 64 ordinary and 96
balanced validation tables for both saved steps. A separate
[exposure audit](check_exposure.py) verifies the examples per loss,
source identity, class counts and query totals against the saved schedule
and training log.

Both original runs were interrupted. Their verified checkpoints carried
model, optimizer, histories and the full schedule into continuations.
A resumed at step 2,250, B at 250. Final measurement times and peaks
cover only the resumed work. The modeled reservation total counts both
attempts. A reservation is an upper-bound estimate, not settled billing.

## When to start screening mixtures

**Hold at 2,500 steps.** The [readiness check](screen_readiness.py)
requires both seeds to beat the linear and five-neighbor controls on
development datasets. It also checks for degradation after permuting
context labels on 192 independent synthetic problems. Each comparison
requires a positive lower bound for its paired interval.

| Comparison | Gain A | Gain B | 95% paired interval | Result |
|---|---:|---:|---:|---|
| Over linear | .0034 | .0025 | [−.0245, .0269] | Uncertain |
| Over 5-NN | .0466 | .0458 | [.0154, .0833] | Pass |
| Over permuted labels | .3418 | .3524 | [.3344, .3600] | Pass |

Permuting labels retains their frequency and destroys their relationship
with the rows. It hurts 186/192 and 187/192 predictions at the table
level. Mean skill falls from .3271 to −.0146 and from .3347 to −.0178.
For this check we resample whole tables within each task and mechanism.

Compare candidates with identical optimizer settings and example budgets,
fixed validation queries and at least two seeds. Inspect the task-level
results and repeat the most promising comparison at a second scale.
This is a working diagnostic for model development. The
[approved #367 decision procedure](../decision.md) remains separate.

## Reproduce the local comparisons

Use the existing synthetic evidence and the local development data.
[Released reference setup](released.md) describes the isolated interpreter,
`TABLES` and `BASE`. Set `OUT` to a private, fresh directory under
`outputs/issue367-tabicl` beside the archived runs. Supply the verified
`official/single` folder under it. Regenerate the per-run input and
validation reports with [verify_capacity.py](verify_capacity.py) and
[check_exposure.py](check_exposure.py). Recompute predictions with
`python -m mixture367.tabicl_transfer`, passing `--step 896` for the
snapshot. Score the saved predictions again with `--verify`. Retain the
private files locally. The step-zero checks use [check_initial.py](check_initial.py).

```sh
doc=docs/verification/issue367/tabicl
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$doc/paper_controls.py" --tables "$TABLES" --reference "$BASE/reference.json" \
  --out "$OUT/paper-controls.json"
python "$doc/paper_learning.py" --root "$OUT" --steps 2500 \
  --out "$OUT/paper-learning-2500.json"
python "$doc/paper_transfer.py" --root "$OUT" --steps 2500 \
  --learning "$OUT/paper-learning-2500.json" --reference "$BASE/reference.json" \
  --out "$OUT/paper-real-2500.json"
python "$doc/paper_errors.py" --root "$OUT" --tables "$TABLES" \
  --study "$OUT/paper-real-2500.json" --reference "$BASE/reference.json" \
  --out "$OUT/paper-errors-2500.json"
for letter in a b
do
  run="paper-v2-2500-$letter"
  python -m mixture367.tabicl_panel --run "outputs/issue367-tabicl/$run/continuation" \
    --out "$OUT/$run-panel.json"
done
python "$doc/screen_readiness.py" --root "$OUT" --step 2500 \
  --reference "$BASE/reference.json" --out "$OUT/readiness-2500.json"
```
