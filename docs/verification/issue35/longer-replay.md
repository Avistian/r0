# Replay the medium-width comparison

## Verify the published result offline

Use the repository [Python environment](../../../README.md#verification-environments)
and run from the project root. Both decisions must replay before the
duration calculation can compare them. The last two commands create
a local page with no external assets. Use fresh output filenames.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
V=docs/verification/issue35
python -m architecture35.report verify "$V/medium"
TEMP=$(mktemp -d)
python -m architecture35.duration "$V" --out "$TEMP/duration.json"
cmp "$TEMP/duration.json" "$V/medium/duration.json"
python -I -S "$V/longer.py" "$TEMP/longer.html"
echo "$TEMP/longer.html"
```

[The decision replay](../../../scripts/architecture35/evidence.py) recalculates
Skill from Brier scores and RMSE, pairs both seeds per dataset and checks
the selection rule. [The duration calculation](../../../scripts/architecture35/duration.py)
pairs the two checkpoints of each trained model. It also checks the
historical error tables against their hashes, row order and constant
predictor errors. Use the [dataset numbering and manual reduction](reproduce.md#1-replay-the-decision-with-no-external-data)
with `medium/errors-10000.csv` and omit the fourth layout.

To isolate the second half of a run take Skill at 10,000 minus Skill at
5,000 on each dataset and seed, then average the two seeds. Take the
mean for each task and average the three means. To measure a change
in lead, subtract A's change from a challenger's change on each pair.
In both cases the 10,000 bootstrap samples draw datasets separately
within each task, preserving the seeds, layout and checkpoint pairings.
The intervals describe dataset sampling on this panel. They do not
measure training variability beyond these seeds.

## Check input separation

For the private steps, follow [the existing preparation procedure](reproduce.md#2-verify-the-archive-and-rebuild-the-inputs-on-cpu)
in a fresh, private `LAB` directory. Export `LAB` for the Python example
below. The same pinned schedules, training ranks, context and query
indices apply. This time all four windows enter training, so add the
separate balanced validation tables from the same signed-off archive.

```bash
python -m architecture35.monitors "$LAB/synthetic" "$LAB/prepared"
```

The [monitor builder](../../../scripts/architecture35/monitors.py) checks for
collisions with the training set by identity, source hash and payload
hash. It takes one 768 + 256 view from each of 96 independent synthetic
tables. The [training stream](../../../scripts/architecture35/frozen.py)
addresses only the original 40,000 training views. Only the local
development scorer reads real data.

| Input | SHA-256 |
|---|---|
| Training ranks | `a8b267ec06cc1db0b9be29151239228bafd58706b125ea6c8e635af28da650e5` |
| Monitor index | `52b1d02bef2c389d75f42272f8d6654dd7a1c41a6cada5ae4d99cf6fd19e091a` |
| Monitor ranks | `49cb8652a00446711106bac146a589d31d329ac169bb4c0de9f01ba4d44d6018` |
| GPU source tree | `3ddbab01fa5818d5e30504846e7e59bb2ab0ad51e8996a0fcefa815e7baac0f6` |
| GPU Git archive | `aebcac6672d4923200603d344bdf891aaed74f25a9854f58c44fbf1f2d7f9e57` |

## Inspect the paid protocol

The [plan](long-plan.md) was fixed at commit
`67ba7e3a71890ece88a44795d45e7e8426c06a57`. Here `LEDGERS` is the
private directory with the four pinned earlier ledgers and the new,
append-only extension ledger. The [attempts](medium/attempts.csv) give
every reservation, source revision and update boundary. The commands
below preview a reservation and spend nothing. Each dependent preview
requires an actual operator receipt. Issuing additional paid runs
requires separate authorization.

```bash
SURVEY="$LAB/cloud/surveyMedium01"
python -m architecture35.launch --ledgers "$LEDGERS" --cache "$LAB/prepared" \
  --profile medium --out "$SURVEY"
# Once the operator has the survey result
python -m architecture35.audit "$SURVEY"
```

The survey ran both specialists at 4,096 × 512 and 10,240 × 512,
then timed 64 updates per layout on the paired stream after warmup.
It admitted 10,000 steps. The fixed optimizer follows the prior
[repair](repair-plan.md). Use `ARM` in `tabicl`, `axial`, `latent-row`
and `SEED` in `36701`, `36702`.

```bash
KEY="medium-muon-$ARM-$SEED"
FIRST="$LAB/cloud/$KEY-01"
python -m architecture35.launch --ledgers "$LEDGERS" --cache "$LAB/prepared" \
  --profile medium --survey "$SURVEY" --arm "$ARM" --seed "$SEED" \
  --steps 10000 --out "$FIRST"
```

The operator adds the [staging receipt and submission flag](reproduce.md#4-inspect-the-modal-execution-protocol)
only to authorized launches. Each worker stops 95 seconds before the
1,650 s timeout to allow a final checkpoint and evidence transfer.
If the returned cursor is short of 10,000, use a fresh output folder
and append `--start STEP --resume PREVIOUS_FOLDER`. STEP is the last
persisted update. Record the folders containing opening, midpoint and
final weights as `FIRST`, `MID` and `FINAL`. A successful resume loads the
optimizer, weights, step and task counters, then reads the next four
views by index. The report follows each checkpoint hash back to zero.

## Score and audit the private checkpoints on CPU

For each of the six cells run the following. All real features, targets
and query predictions stay local. Every checkpoint uses one predictor
per task, and every query is scored once per model.

```bash
export CUDA_VISIBLE_DEVICES=""
python -m architecture35.confirm --folder "$FINAL" --cache "$LAB/prepared" \
  --out "$LAB/confirm/$KEY.json"
for step in 0 5000 10000; do
  case "$step" in
    0) folder=$FIRST ;;
    5000) folder=$MID ;;
    10000) folder=$FINAL ;;
  esac
  python -m architecture35.evaluate --tables "$TABLES" --profile medium \
    --arm "$ARM" --seed "$SEED" --steps 10000 --method muon --step "$step" \
    --folder "$folder" --out "$LAB/eval/$KEY-$step"
done
```

The 1,500 and 5,000 step measurements track learning. At the end,
both the A100 BF16 and CPU FP32 checks must pass. Shuffle the context
labels while keeping all features and query targets fixed. For binary
and multiclass tasks require a Brier improvement of at least 0.005
over both the shuffled model and the constant predictor. Also require
median spread of at least 0.02 in total variation about the mean
prediction. For regression require at least 0.05 RMSE improvement
in context-standardized units and a median prediction to target
standard deviation ratio of at least 0.10.

After all six have finished, rebuild the anonymous report. The build
checks opening weight equality on shared tensors and replays all
scores against private truth. Passing the public replay alone cannot
prove that the training and query rows were correct.

```bash
python -m architecture35.report build --root "$LAB" --survey "$SURVEY" \
  --ledgers "$LEDGERS" --tables "$TABLES" --out "$LAB/released/medium"
python -m architecture35.costs --root "$LAB" --ledgers "$LEDGERS" \
  --profile medium --out "$LAB/costs"
```

## Check the minority decision rule

After freezing the ranking, replay the 5,000 and 10,000 step predictions
on the 16 binary datasets with a minority share below 20% in context.
The [script](thresholds.py) checks the prediction and model receipts
and reproduces the default recall, majority recall and zero-hit counts
before reporting the second decision rule. Use a fresh output path.

```bash
python "$V/thresholds.py" --eval "$LAB/eval" --tables "$TABLES" \
  --out "$TEMP/thresholds.csv"
cmp "$TEMP/thresholds.csv" "$V/medium/thresholds.csv"
```

Choose the less frequent context label. The default rule takes the
most probable label. The second rule calls the minority class only if
its predicted probability exceeds that label's fraction in context.
No query labels determine the threshold. Compute recall and false
positives separately on each dataset, then average the rates across
datasets and seeds. This post hoc diagnostic never enters Skill or
the decision.

## Check interactions between query rows

Use the first monitor of each task for every final model. Keep the
first query fixed. First erase the other 255 queries, then remove
them. The former preserves the tensor shape, so exact equality
is expected. The latter can change floating-point reduction order.
Keep the maximum absolute difference in raw logits or quantile outputs.

```bash
python - <<'PY'
import csv
import os
from pathlib import Path
import torch
from architecture35 import audit, evaluate, frozen, monitors, stability, train

torch.set_num_threads(1)
root = Path(os.environ["LAB"])
cache = root / "prepared"
entries = monitors.verify(cache)
data = frozen.read(cache / "monitor.bin", monitors.DATA, "cpu")
cases = {}
for entry in entries:
    cases.setdefault(stability.kind(entry[-1]), entry)
assert set(cases) == set(monitors.COUNTS)
rows = []
with torch.inference_mode():
    for arm in train.RETAINED:
        for seed in frozen.SCHEDULES:
            recipe = train.Recipe(arm, seed, "medium", 10000, "muon")
            folder, = [
                p.parent
                for p in (root / "cloud").glob(f"medium-muon-{arm}-{seed}-*/result.json")
                if audit.read(p).get("step") == recipe.steps and not audit.read(p)["exit_code"]
            ]
            net = evaluate.load(recipe, folder, recipe.steps)
            for task, entry in cases.items():
                model = net.regression if task == "regression" else net.classification
                x, y, _ = frozen.unpack(data, entry)
                def first(a):
                    result = model.forward_prepared_tables(a, y, schedule=train.schedule(a.size(1)))
                    return result[0, 0].clone()

                ref = first(x)
                erased = x.clone()
                erased[:, y.size(1) + 1:] = 0
                repeated = first(erased)
                alone = first(x[:, :y.size(1) + 1])
                assert torch.isfinite(ref).all() and torch.isfinite(alone).all()
                assert torch.equal(ref, repeated)
                delta = (ref - alone).abs().max().item()
                rows.append(dict(arm=arm, seed=seed, task=task, erased=0, removed=delta))
                print(rows[-1], flush=True)

assert len(rows) == 18
with (root / "isolation.csv").open("x", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
print("comparisons", len(rows), "max difference", max(r["removed"] for r in rows))
PY
```
