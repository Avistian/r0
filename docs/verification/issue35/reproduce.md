# Reproducing the frozen comparison

## 1. Replay the decision with no external data

Use the repository Python environment described in the
[setup instructions](../../../README.md#verification-environments).
Run from the root of this checkout. `verify` does no training, downloads
or cloud calls. Its inputs are the released error tables, hardware
records and decision files.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
python -m architecture35.report verify docs/verification/issue35/small
python3 scripts/run_check.py pytest tests/model/test_*35.py
```

The `errors-*.csv` rows follow the order of the
[pinned descriptors](../issue366/search/robust/tabarena.csv) after
[the original filter](../../../src/r0/modules/comparison/lib/arena.py#L34-L42).
Keep the 48 of 51 descriptors with at most 256 predictors. Number
the retained rows from 1. This matters when reproducing the two
examples in [the analysis](analysis.md).
The two numbers after every architecture name in the header identify
the initialization and shuffle seed. Each data row contains one error
for each architecture and seed. Regression errors are in their own
target units. Compare within a row before averaging. The `simple` column
is the error from a context-only constant predictor, using empirical
class frequencies or the mean. Skill is the reduction in error divided
by the sum of errors. A perfect tie at zero has Skill zero.

For a quick manual check, take a classification row. For each query, sum
squared differences between the probabilities and the one-hot label across
all classes. Average those sums over the queries. For regression take the
square root **after** averaging squared residuals. The paired effect for a
dataset is the mean over seeds of challenger Skill minus control Skill.
The three task types each get one third of the final score.

Public replay checks the 48 paired error rows at every checkpoint, the
two seed columns, the three task counts, the fixed baselines, the FLOP
and allocation evidence, both synthetic confirmations per trained model,
the repair rule, the intervals and selection rules. The public
numbers alone cannot prove which examples a model saw. The private
audit below checks model, split, source and query identities and the
per-query reduction.

### Recalculate sensitivity with only standard Python

This short exercise reproduces the mean gains, the range after omitting
one dataset, the exploratory context breakdown and the minority-class
summary. Run it from the project root using only the two public CSVs.
For the context comparison each dataset votes once. For the main
comparison each task has equal weight regardless of dataset count.

```bash
python - <<'PY'
import csv
from pathlib import Path
from statistics import fmean

base = Path("docs/verification/issue35/small")
with (base / "errors-5000.csv").open() as stream:
    results = list(csv.DictReader(stream))
with (base / "minority.csv").open() as stream:
    rare = list(csv.DictReader(stream))
tasks = ("binary", "multiclass", "regression")

def skill(row, arm, seed):
    a, b = float(row["simple"]), float(row[f"{arm}_{seed}"])
    return (a - b) / (a + b) if a + b else 0

def contrast(row, arm):
    return fmean(skill(row, arm, s) - skill(row, "tabicl", s) for s in (36701, 36702))

def overall(rows, arm):
    return fmean(fmean(contrast(r, arm) for r in rows if r["task"] == t) for t in tasks)

for arm in ("tabicl", "axial", "latent-row", "induced-icl"):
    effects = [overall(results[:i] + results[i+1:], arm) for i in range(len(results))]
    print(arm, "gain", overall(results, arm), "omissions", min(effects), max(effects))
    for lo, hi in [(0, 768), (768, 1536), (1536, 3072)]:
        rows = [r for r in results if lo < int(r["context"]) <= hi]
        print(hi, len(rows), fmean(contrast(r, arm) for r in rows))
    for step in (0, 5000):
        pair = [r for r in rare if r["arm"] == arm and int(r["step"]) == step]
        print(step, "ROC AUC", fmean(float(r["roc_auc"]) for r in pair),
              "no hits", sum(int(r["no_hits"]) for r in pair))
PY
```

For B the mean gain is about 0.00077. Leaving out one dataset at a
time produces both signs. The AUC shows a different property, the
probability of ranking a random minority example above a random
majority example, with ties worth half credit. A score of 0.4 can
rank every minority case ahead of a majority score of 0.1, yet still
produce zero minority predictions at the default binary threshold.
The [fixture](../../../tests/model/test_evidence35.py) demonstrates
this case and a tied pair. This additional analysis has no vote in
the [decision](small/decision.json).

## 2. Verify the archive and rebuild the inputs on CPU

For a private replay use the original `search-repeat-10000.zip` from
[the corrected draw](../issue367/tabicl/context-replay.md). The previous
private prediction files are needed only for the historical cross-check.
Keep real tables and all query files in local, access-controlled storage.
Use new private output directories for each experiment. Here `LAB` denotes
the experiment directory, `ZIP` the archive, `TABLES` the private
`tabarena-v01` folder, and `PRIOR` the previous #367 prediction folder.

```bash
umask 077
mkdir -p "$LAB/cloud" "$LAB/eval"
python -m architecture35.frozen "$ZIP" "$LAB/prepared" --workers 3
python - "$ZIP" "$LAB/synthetic" <<'PY'
import json
import sys
from pathlib import Path
from mixture367 import typed_bundle

pins = json.loads(Path("scripts/mixture367/search-repeat-pins.json").read_text())
typed_bundle.stage(Path(sys.argv[1]), Path(sys.argv[2]), pins["index"], pins["archive"])
PY
python -m architecture35.preflight --pool "$LAB/synthetic" --cache "$LAB/prepared" \
  --tables "$TABLES" --archived "$PRIOR"
```

[Preflight](../../../scripts/architecture35/preflight.py) compares logits,
quantile outputs and losses on both sides of each pass boundary with the
original #367 pipeline. The comparison covers 32 training views per seed
and all three task types. It separately recomputes 96 archived errors,
two seed scores, the aggregate and the interval. The historical score
0.34911013683205316 belongs to a different training setup.

## 3. Understand the controlled inputs

Every pass shuffles all 10,000 synthetic tables. A table supplies four
disjoint views, each with 768 context and 256 query rows. The paired
arms use identical views at each step. The training cache contains the
rank features and separate context and loss targets. The model receives
features and context labels, while the loss consumes query targets.
The only real data are the local development splits for scoring.

| Artifact | SHA-256 |
|---|---|
| ZIP | `b176e3ea3f21ab7c30f01a472d6d8628981dd844ed52e4cece8265766e7d81ef` |
| Source index | `35d3d02d96e092df8e61f9416507edfd0e5d5e8ab702159a6a269fe12be4c778` |
| Seed 36701 schedule | `571b5e466967da6105689186d2e1c39073e9853a69da45b2a0f6c7476bd8361f` |
| Seed 36702 schedule | `a234f6328dabc848bc14a3d4674d37049aceccfefd4e8b5835ded1189a6f853e` |
| Derived manifest | `7716d29db4d4848cf49b87c9ff522b8d98cc1d8b8640fa62b51408c601b4e436` |
| FP32 ranks and labels | `a8b267ec06cc1db0b9be29151239228bafd58706b125ea6c8e635af28da650e5` |
| Original GPU source tree, excluded | `bef4558cb961cdc0bf25931d8d13e91640d54d7c558f54eddc55f904e52d9359` |
| Repair pilot and training source tree | `4b097fdda59bcfb8e17bc1039dd73f95055ad82efab267810f5a15db4a066e62` |
| Development identity and order | `c33b3b11489994550b9a98e31e3200829dd5a0554f9d88b958e4bb69f89eb965` |

The source tree digest hashes the recursive Git tree listing of the
[explicit payload](../../../scripts/architecture35/launch.py). The Git
archive SHA also includes the commit ID and can change after an edit
to a report. A change to the bundled tree requires requalification.

To check the draw's composition, count only the training index from
section 2. The archive's total number of files includes monitor tables.

```bash
python - "$LAB/synthetic/index.json" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median

rows = json.loads(Path(sys.argv[1]).read_text())
assert len(rows) == len({r["identity"] for r in rows}) == 10000
assert {r["role"] for r in rows} == {"search"}
for key in ("origin", "task_type", "classes"):
    print(key, Counter(r[key] for r in rows))
widths = [r["active"] for r in rows]
print(min(widths), median(widths), max(widths), sum(w > 64 for w in widths))
PY
```

## 4. Inspect the Modal execution protocol

These are the operator commands for the [repair](repair-plan.md). A
future paid run needs its own authorization. The current reservations
remain charged against the existing cap. The launcher checks the pinned
prior ledgers under `LEDGERS`. Each command below defaults to a local
preview. Each subsequent step needs a verified result from the prior one.

```bash
P=small
PILOT="$LAB/cloud/stabilitySmall01"
SURVEY="$LAB/cloud/resurveySmall01"
python -m architecture35.launch --ledgers "$LEDGERS" --cache "$LAB/prepared" \
  --profile "$P" --stability-pilot --out "$PILOT"
python -m architecture35.launch --ledgers "$LEDGERS" --cache "$LAB/prepared" \
  --profile "$P" --pilot "$PILOT" --out "$SURVEY"
python -m architecture35.audit "$SURVEY"
```

For the authorized run, staging used
`python -m architecture35.stage --cache "$LAB/prepared" --receipt "$LAB/staged01.json" --upload`.
The foreground process kept the temporary input volume alive. Workers
mounted its 92 compressed pieces read-only and verified the reconstructed
bytes before use. Only the synthetic cache and the source bundle were
staged. A resumed worker also receives its own training checkpoint.
Submitting requires adding `--receipt "$LAB/staged01.json" --submit`
to a launcher preview. The audit command needs the returned survey.

The pilot runs the two methods on the same first 1,500 updates. The
launcher binds the qualifying survey to the pilot and training to the
survey. Use the audited method and horizon for local scoring. Stop on
a failed pilot or a zero horizon. Keep identical settings across seeds.

```bash
METHOD=muon
STEPS=5000
KEY="$P-$METHOD-$ARM-$SEED"
python -m architecture35.launch --ledgers "$LEDGERS" --cache "$LAB/prepared" \
  --profile "$P" --survey "$SURVEY" --arm "$ARM" --seed "$SEED" --steps "$STEPS" \
  --out "$LAB/cloud/$KEY-01"
```

Use `tabicl`, `axial`, `latent-row` and `induced-icl`, each at seeds
36701 and 36702. Only a returned, verified state can supply
`--start STEP --resume PREVIOUS_FOLDER` for another reservation with a
fresh output folder. Step is the last persisted update. The full model
and optimizer resume from the recorded state. The stream resumes at
step + 1. The audit follows the hashes back to zero. Missing final
results, duplicate terminal results, changed recipes, gaps, altered
weights or a different survey block the comparison.

## 5. Score locally and replay the private evidence

Use a separate CPU process per checkpoint. For a single unbroken run,
`CELL` supplies all three checkpoints. For a resumed run, pass the
first, midpoint and final folders to their corresponding commands.
Use the last for both label controls. The first uses 48 new synthetic
windows disjoint from the pilot sample and checks the GPU conclusion in
FP32. The second repeats the original diagnostic on the pilot windows
to trace variation inside the model. Only the first gates the comparison.

```bash
CELL="$LAB/cloud/$KEY-01"
mkdir -p "$LAB/reprobes"
python -m architecture35.confirm --folder "$CELL" --cache "$LAB/prepared" \
  --out "$LAB/confirm/$KEY.json"
python -m architecture35.probe --folder "$CELL" --cache "$LAB/prepared" \
  --out "$LAB/reprobes/$KEY.csv"
for step in 0 $((STEPS / 2)) "$STEPS"; do
  CUDA_VISIBLE_DEVICES="" python -m architecture35.evaluate \
    --tables "$TABLES" --profile "$P" --arm "$ARM" --seed "$SEED" --steps "$STEPS" \
    --step "$step" --folder "$CELL" --method "$METHOD" --out "$LAB/eval/$KEY-$step"
done
# After all eight cells have passed both confirmations
python -m architecture35.report build --root "$LAB" --survey "$SURVEY" \
  --ledgers "$LEDGERS" --tables "$TABLES" --out "$LAB/released/$P"
python -m architecture35.costs --root "$LAB" --ledgers "$LEDGERS" --out "$LAB/costs"
```

Add `--replay` to an evaluation command to read existing predictions and
validate their scores without predicting again. Building the report
checks every common weight at initialization and replays every raw query
file independently against local truth. The original, excluded 7,500-step
screen used `--method original`, a bare profile prefix in filenames and
`--starts` at step zero only. The [CPU reconstruction](../../../scripts/architecture35/initial.py)
for that screen used the training image to match the recorded starting
hashes. The repaired worker stores its opening checkpoint directly.
The report command only produces diagnostics for the excluded screen.
A survey which cannot support the registered minimum only produces
hardware evidence.

The intervention CSVs for the explanatory figure concatenate the probes
in arm order and then seed order. The excluded screen also includes the
archived #367 positive control, obtained with `probe --reference` and
`--folder` pointing to its original ZIP. The chart excludes that row.
To redraw the figure from the two public files, run the following in a
fresh local directory with the checkout path in `ROOT` and the same
Python path as above.

```bash
python - <<'PY'
import csv
import os
from pathlib import Path
from architecture35.plots import intervention

def rows(part):
    base = Path(os.environ["ROOT"]) / "docs/verification/issue35"
    with (base / part / "intervention.csv").open() as stream:
        return list(csv.DictReader(stream))

Path("intervention.svg").write_text(intervention(rows("diagnostic"), rows("small")))
PY
```

The costs command is local by default. An authorized operator can request
`--posted --staged "$LAB/staged01.json"` to match the billing report against
known applications and the staging volume. The [environment API](https://modal.com/docs/sdk/py/latest/Environment#billingreport)
excludes the incomplete final hour. Missing amounts remain unknown.
The authorization ledger never reclaims an interrupted attempt.

## 6. Check a trained predictor for information passing between queries

The [model tests](../../../tests/model/test_architecture35.py) include
perturbations, gradients, reordering and tiling checks. The following
extra check uses the eight final model states. Select the first synthetic
confirmation window of each task. Save the first query output. Erase the
features of the other 255 queries and repeat. Finally, remove those rows
entirely. In this experiment all raw logits or quantile outputs for the
first query stayed bit-identical when other features were zeroed.
Removing rows changed the tensor shape, with a largest absolute
difference of 0.00000668 across all 24 comparisons. This is a local
FP32 check on those windows.

Export `LAB` before running from the project root. These paths match
the recorded uninterrupted submissions.

```bash
python - <<'PY'
import os
from pathlib import Path
import torch
from architecture35 import evaluate, frozen, stability, train

torch.set_num_threads(1)
root = Path(os.environ["LAB"])
cache = root / "prepared"
meta = frozen.verify(cache)
data = frozen.read(cache / "ranks.bin", meta["data"], "cpu")
cases = {}
for i in stability.sample(meta, 7500, confirm=True):
    entry = meta["entries"][i]
    cases.setdefault(stability.kind(entry[-1]), entry)

assert set(cases) == {"binary", "multiclass", "regression"}
changes = []
with torch.inference_mode():
    for arm in train.ARMS:
        for seed in frozen.SCHEDULES:
            recipe = train.Recipe(arm, seed, "small", 5000, "muon")
            path = root / "cloud" / f"small-muon-{arm}-{seed}-01"
            net = evaluate.load(recipe, path, recipe.steps)
            for task, entry in cases.items():
                model = net.regression if task == "regression" else net.classification
                x, y, _ = frozen.unpack(data, entry)
                def first(a):
                    result = model.forward_prepared_tables(a, y, schedule=train.schedule(a.size(1)))
                    return result[0, 0].clone()

                ref = first(x)
                changed = x.clone()
                changed[:, y.size(1) + 1:] = 0
                repeated = first(changed)
                alone = first(x[:, :y.size(1) + 1])
                assert torch.isfinite(ref).all() and torch.equal(ref, repeated)
                delta = (ref - alone).abs().max().item()
                changes.append(delta)
                print(arm, seed, task, "zero other queries", "identical", "remove others", delta)
print("comparisons", len(changes), "largest absolute difference", max(changes))
PY
```
