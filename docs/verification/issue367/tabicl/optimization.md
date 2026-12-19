# Initialization and query collapse in the 1.93M transformer

We tested whether the [previously observed loss of query
variation](scaling.md#tracing-the-nearly-constant-predictions) depends on the
starting weights. These are local CPU optimization experiments on synthetic
data. They use the single shared TabICLv2-style transformer in this checkout.
No benchmark checkpoint or prediction enters training.

## What changed

Every 1.93M condition uses the same three stages, 1,930,537 trainable parameters,
ten classification logits and 999 regression quantiles. The initialization
options affect the starting weights once. They introduce no inference
modules. The Q and K projections are independent parameters throughout
training. The original initialization remains the default.

| Condition | Initial values | AdamW learning rate |
|---|---|---:|
| default | Original independent weights | 0.0005 |
| zero | Zero attention output and last feedforward weights in every residual block | 0.0005 |
| scaled | Multiply those same weights by 0.1 | 0.0005 |
| aligned | Start from scaled and copy each in-context query matrix to its key matrix | 0.0005 |
| labels | Start from aligned and initialize label embeddings, last attention block and prediction heads together | 0.0005 |
| labels-low | Same starting weights as labels | 0.0001 |

In the last two experiments, a QR decomposition of the centered, randomly
initialized late target embeddings gives 11 orthonormal directions. Ten
encode class IDs and one encodes the standardized regression target.
The last attention block starts with Q and K insensitive to these directions.
Its V and output matrices start as the projection onto them. This encourages
attention weights to reflect row similarity while the values convey labels.
The residual path also carries row information, so the resulting logits are
not exact weighted class proportions.

The output MLP starts with mirrored identity matrices in its first layer.
Since GELU(x) − GELU(−x) = x, a pair of opposite output weights starts as
a linear decoder. The initial classification gain is four. The regression
gain is one for each quantile, so the quantiles must learn to separate.
These choices are local hypotheses. The label treatment changes several
matrices at once. Its effect cannot be assigned to any one of them.

## Protocol

- Each 768-update run starts from scratch with seed 36701. All use the
  [same schedule](scaling.md#what-is-frozen) with 3,072 distinct tables,
  four per update, 96 context rows and 32 queries. Total exposure is
  98,304 query targets. The four active synthetic sources supply 768 tables
  each. Training order, validation IDs, query IDs and optimizer settings
  other than the stated learning rate are the same.
- To check sensitivity to initialization, we also ran default, scaled and
  labels-low for 384 updates with model seed 36702 and data seed 36701.
  The first 1,536 training tables are identical across the two seeds.
  These partial repeats check trajectories, not the final 768-step ranking.
- The development screen uses five binary, 33 multiclass and 26 regression
  tables. Each table counts once. Lower scores are better. The metrics are
  binary and multiclass Brier score and context-standardized regression RMSE.
  The constant predictor always uses the context frequencies or mean. The
  permutation control preserves row inputs and the label histogram, and
  averages three deterministic shuffles per table.
- For the additional check, prefer a trial with error below both controls
  in each task type. Among trials with equal status, choose the largest
  mean of the three proportional error reductions against the constant
  predictor. We set this exploratory rule during training. We did not use
  the additional tables to choose the trial.
- Keep the original 64 validation tables out of the additional check.
  Extend the deterministic block 94 draw by 320 tables, 80 per source.
  Verify identical training and reserved block 95 schedules and the entire
  original validation prefix. Score only the new suffix. The extra tables
  share a generator block with the initial validation set. They check
  sensitivity to task sampling within that block. They do not measure
  generalization to a different generator, seed distribution or real panel.
  No block 95 query outcomes enter this study.

## Results on the original validation tables

These measurements come from a single training schedule. The first row
uses the 241K model from the previous study. The remaining rows use the
1.93M transformer. [Aggregate JSON](optimization.json) contains the learning
curves, shuffled-label errors, query variation, fingerprints and schedule
digests. The values in each curve follow binary, multiclass, regression order.

| At update 768 | Binary Brier | Multiclass Brier | Regression RMSE |
|---|---:|---:|---:|
| Constant | 0.48186 | 0.80776 | 1.01539 |
| cpu-768 | 0.41870 | 0.83452 | 0.80510 |
| small-768 | 0.47483 | 0.84358 | 1.00950 |
| zero | 0.47107 | 0.82931 | 0.82233 |
| scaled | 0.43578 | 0.82109 | 0.78815 |
| aligned | 0.41234 | 0.81789 | 0.80984 |
| labels | 0.43923 | 0.71606 | 0.81705 |
| labels-low | 0.50325 | 0.68806 | 0.83773 |

### Query collapse

The change from default to scaled affects only the initialization of
residual output weights. On the [same hidden-state trace](scaling.md#tracing-the-nearly-constant-predictions)
median relative query variation at the final normalization grew from .00904
to .16803. With aligned it reached .22496. The improvement is also visible
in the predictions. The table shows median within-table prediction spread
using total variation for classification and context standard deviations
for regression.

| At update 768 | Binary | Multiclass | Regression |
|---|---:|---:|---:|
| cpu-768 | 0.12781 | 0.09431 | 0.47474 |
| small-768 | 0.00052 | 0.00094 | 0.00615 |
| zero | 0.14865 | 0.11196 | 0.49561 |
| scaled | 0.15800 | 0.09533 | 0.43394 |
| aligned | 0.16201 | 0.08582 | 0.42447 |
| labels | 0.15465 | 0.24457 | 0.36777 |
| labels-low | 0.11583 | 0.23550 | 0.36751 |

Increased spread by itself is insufficient. For example, scaled still has
worse multiclass Brier than the constant predictor. Its regression error
falls from 1.010 to 0.788, and shuffling the context labels raises the
error back to 1.020.

### Partial repeat with the second seed

| At update 384 | Binary Brier | Multiclass Brier | Regression RMSE |
|---|---:|---:|---:|
| small-768 | 0.49932 | 0.84685 | 1.01293 |
| baseline-b | 0.50966 | 0.84075 | 1.01447 |
| scaled | 0.44824 | 0.82517 | 0.87722 |
| scaled-b | 0.51193 | 0.83619 | 0.87451 |
| labels-low | 0.47057 | 0.72969 | 0.97567 |
| labels-low-b | 0.50344 | 0.74495 | 0.91828 |

The suffix `-b` indicates model seed 36702. Scaling the residual output
weights improves regression on both seeds. The label initialization with
the lower learning rate improves multiclass on both seeds. Binary scores
on five tables fluctuate. We have no second-seed evidence at 768 updates.

### Separate validation check

The screen selected **labels** for the check below. Positive differences
mean that the candidate has lower error. The intervals for the difference
from the original 1.93M model use 10,000 paired within-task bootstrap
resamples of tables with NumPy seed 36701, in the task order below.
They are descriptive 2.5% and 97.5% percentiles. They do not measure
uncertainty due to training seeds, block choice or model selection.

| Task | Tables | Constant | 241K | 1.93M default | labels | Shuffled labels | Default minus labels [interval] |
|---|---:|---:|---:|---:|---:|---:|---:|
| binary | 28 | 0.43615 | 0.36122 | 0.45094 | 0.37393 | 0.48626 | +0.0770 [+0.0331, +0.1216] |
| multiclass | 175 | 0.75680 | 0.74282 | 0.79914 | 0.65360 | 0.81489 | +0.1455 [+0.1186, +0.1729] |
| regression | 117 | 0.99961 | 0.82825 | 0.99294 | 0.85138 | 1.02924 | +0.1416 [+0.1044, +0.1815] |

The labels condition reduced mean error relative to the original 1.93M
model by 17.1% for binary, 18.2% for multiclass and 14.3% for regression.
It also beats the constant and shuffled-label controls on each task type.
Against the 241K model, the 1.93M candidate has better multiclass Brier.
Its mean binary and regression errors are higher. The paired interval for
the difference from the 241K model includes zero for binary and excludes
zero for regression in favor of the smaller model.

Use this checkpoint as evidence that the larger transformer can learn
from the mixed synthetic data. This run does not establish that scaling
helps across tasks. The winning configuration has one full-length seed.
Repeat it with independent model and data seeds before freezing a learner.
No run here determines the #367 mixture, qualifies GPU memory or tests
performance against pretrained TabICLv2 or Mitra.

### More context at inference

With the weights frozen and the same 32 queries on each of the original 64
tables, increasing context from 96 to 512 rows changed binary Brier from
.43923 to .39461, multiclass Brier from .71606 to .69898 and standardized
regression RMSE from .81705 to .76826. The context standard deviation used
to normalize regression error also changes. These are exploratory results
on the development sample used to pick the checkpoint.


## Reproduce

Use the repository environment and a fresh output directory with all four
pinned synthetic pools under `S1`. The commands below run locally and
sequentially. The 241K comparison uses the [earlier CPU run](scaling.md)
with the 768-update schedule. The training command without `--init`
retains its original behavior.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

train_condition() {
    local run="$OUT/$1"
    python -m mixture367.tabicl_train --pool "$S1" --out "$run" \
        --schedule-version 1 --mixture native,history,nine-wide,equal-weight --profile "$2" \
        --steps "$3" --interval 128 --validation 64 --context 96 --queries 32 \
        --batch 4 --init "$4" --lr "$5" --seed "$6" --data-seed 36701 &&
    python -m mixture367.tabicl_eval --run "$run" --pool "$S1" \
        --check-context --out "$run/validation-check.json"
}

train_condition cpu-768 cpu 768 default 0.0005 36701
train_condition small-768 small 768 default 0.0005 36701
for mode in zero scaled aligned labels; do
    train_condition "$mode" small 768 "$mode" 0.0005 36701
done
train_condition labels-low small 768 labels 0.0001 36701
train_condition baseline-b small 384 default 0.0005 36702
train_condition scaled-b small 384 scaled 0.0005 36702
train_condition labels-low-b small 384 labels 0.0001 36702

for name in cpu-768 small-768 labels; do
    python -m mixture367.tabicl_eval --run "$OUT/$name" --pool "$S1" \
        --check-context --extra-validation 320 --out "$OUT/$name-extra.json"
done
sha256sum "$OUT"/*/schedule.json
```

To repeat the longer-context diagnostic for the selected run, export
`S1` and `OUT` and run the following Python from the checkout with the
same environment.

```python
import os
import json
from pathlib import Path
from r0.modules import model
from mixture367.tabicl_train import evaluate, sample
from mixture367 import mixture_schedule

root = Path(os.environ["S1"])
run = Path(os.environ["OUT"]) / "labels"
report = json.loads((run / "validation-check.json").read_bytes())
net = model.load_tabicl(run / "inference.npz")
assert model.weight_fingerprint(net) == report["fingerprint"]
plan = mixture_schedule.manifest(root, report["spec"])
assert mixture_schedule.digest(plan) == report["schedule_sha256"]
for context in (96, 512):
    inputs = (sample(root, row, context, 32) for row in plan["validation"])
    print(context, evaluate(net, inputs))
```
