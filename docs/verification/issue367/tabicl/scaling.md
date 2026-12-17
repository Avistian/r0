# Can the same transformer support a mixture screen?

These are local CPU development checks of a single transformer. We have
made no mixture selection. The target is competitive single-table learning
at TabICLv2 or Mitra level. None of these checks measure that target.

## Keep the decisions in order

1. Check that the learner can use labels on fresh synthetic tasks. A loss
   decrease alone can reflect learning label frequencies. Check classification
   and regression separately. Check that useful behavior survives increased
   width and longer contexts.
2. [#367](https://github.com/Avistian/r0/issues/367) fixes the learner for
   mixture selection. The ticket specifies the older 7,047,159-parameter
   learner, 2,500 updates on 10,000 tables of 4,096 rows and a 48-dataset
   development panel. The experiments below use a different model and a
   shorter schedule. Replacing the ticket's learner would require a new
   recorded decision and a fresh matched reference run for all contrasts.
   See the [four-arm update](../decision.md) on Revised split.
3. [#35](https://github.com/Avistian/r0/issues/35) replays the frozen
   training stream across architectures. Keep order, inputs, objectives,
   budgets and validation splits fixed for a trunk change. Record differences
   in compute and any unavoidable adaptations.
4. [#368](https://github.com/Avistian/r0/issues/368) checks interactions
   when a close result warrants it. Leave the
   [reporting panel](https://github.com/Avistian/r0/issues/407) outside
   selection. [#352](https://github.com/Avistian/r0/issues/352) and
   [#37](https://github.com/Avistian/r0/issues/37) govern scaling and costs.

## Reproduce the local checks

Set `S1` to the directory containing all four published `<arm>/pool`
directories and `OUT` to a new output root. No network or provider is needed.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for profile in cpu small medium; do
    run="$OUT/$profile"
    python -m mixture367.tabicl_train --pool "$S1" \
        --schedule-version 1 --mixture native,history,nine-wide,equal-weight --profile "$profile" \
        --out "$run" --steps 128 --interval 64 --validation 64 \
        --context 96 --queries 32 --batch 4 --lr 0.0005
    python -m mixture367.tabicl_eval --pool "$S1" --run "$run" \
        --check-context --out "$run/validation-check.json"
done
sha256sum "$OUT"/*/schedule.json
```

For the longer check set the profiles to `cpu small`, choose a fresh
output root and use `--steps 768 --interval 128`. The two schedules share
the same first 512 training tables. Each run starts from scratch. These are
fixed-order, single-seed checks. They use 96 context and 32 query rows per
table. They do not measure mixture quality or statistical significance.

| Profile | Cell width | Heads | Inducing states | Column / row / ICL layers | Shared parameters |
|---|---:|---:|---:|---:|---:|
| cpu | 16 | 2 | 8 | 1 / 1 / 2 | 241,017 |
| small | 48 | 4 | 32 | 2 / 2 / 4 | 1,930,537 |
| medium | 80 | 8 | 64 | 2 / 2 / 8 | 8,190,949 |
| paper | 128 | 8 | 128 | 3 / 3 / 12 | 29,102,177 |

These names are local to the TabICLv2 model. They have different dimensions
from the older A100 profiles. Increasing the profile changes several
dimensions together.

## What is frozen

- `--mixture native` draws a single arm. For a weighted stream, e.g.
  `--mixture native=3,history=1`, every complete four draws contain three
  Native and one History table. Equal shares across all arms above are an
  integration check. Mixing training sources still produces one model.
  Omitting `--mixture` retains the historical Native-only loader and split.
- [The schedule](../../../../scripts/mixture367/mixture_schedule.py) uses the
  pinned publications and ledgers. Each payload is verified when read.
  Training uses blocks 86–93. Block 94 supplies validation and block 95
  supplies a separate 384-table check. Validation and check draw from all
  four arms with equal weights and fixed seeds. Their identities are fixed
  across training seeds, mixtures and profiles for a given task and count.
  Use a multiple of four for equal validation counts.
- Reserve validation and check sources first. The training blocks of
  History and Nine-wide have 3,498 source hashes in common. Within a run,
  skip repeated source hashes across all arms and splits. Reject repeated
  payloads or identities. Stop on shortage. This limits the available
  exposure, especially for single arms. These splits apply to fresh runs
  only. Previous Native experiments used training blocks through 95.
- The model seed defaults to 36701. `--data-seed` can select an independent
  training order. Each `schedule.json` records publication hashes, ordered
  table and source IDs, arm, block, widths, payload digests, task filters,
  batch size and sample sizes. Its SHA-256 binds the checkpoint to those
  inputs. The 128-step schedule hash is
  `d33e21fa6007883469e85f19062f0e0af20f4583b5280e0dc05e9df0201842d6`.
  The 768-step hash is
  `67bc4dcbca708a6a48372e7495f449fee04eac97e06e5b2d8ff99a36e92aae9d`.
- `--resume` restores the same model, optimizer and schedule. Mixture runs
  reject outside warm starts to guard the split. Training logs distinguish
  cross-entropy and mean pinball per quantile, count tables and query
  targets, and include validation at step zero. Validation streams one table
  at a time. The final NPZ contains only one model.
- `--check-context` uses validation only. For each table it compares its
  error with the mean error after three deterministic permutations of its
  context targets. All features, label frequencies, query targets and row
  identities stay fixed. Report Brier score for classification and
  context-standardized RMSE for regression. The constant predictor uses
  context class frequencies or the context target mean for every query. All errors are lower-is-better.
  Omitting that flag in synthetic evaluation accesses the separate block 95
  check. We did not score block 95 for these mixture runs.

## What ran

The [aggregate measurements](scaling.json) include starting and ending
validation errors, weight fingerprints, realized shares and schedule hashes.
The 241K CPU run was replayed after adding task-specific training
logs. Its schedules and inference NPZ files compared byte-for-byte equal.

### Do the models use context labels?

Each pair is the error with the correct labels followed by the error with
shuffled labels. There are five binary, 33 multiclass and 26 regression
tables. The last column counts individual tables on which correct pairing
gave lower error than the average over the three shuffles.

| Parameters | Updates | Binary | Multiclass | Regression | Wins / 64 |
|---:|---:|---:|---:|---:|---:|
| 241K | 128 | .49904 / .50131 | .84570 / .84591 | 1.01492 / 1.01496 | 39 |
| 1.93M | 128 | .55042 / .55286 | .86169 / .86163 | 1.01554 / 1.01566 | 35 |
| 8.19M | 128 | .50462 / .50460 | .86789 / .86789 | 1.01716 / 1.01716 | 39 |
| 241K | 768 | .41870 / .52252 | .83452 / .86854 | .80510 / 1.03935 | 54 |
| 1.93M | 768 | .47483 / .47743 | .84358 / .84297 | 1.00950 / 1.01413 | 47 |

At 128 updates the multiclass and regression differences are tiny across
the three scales. A count of wins alone hides this. The 241K network showed
a clear benefit from correct context after 768 updates on this sample.
The five binary tables provide little evidence for a binary ranking.
Different model sizes have different compute costs at the same exposure.

On these same tables the constant predictor scored .48186 binary, .80776
multiclass and 1.01539 regression. **Hold mixture selection.** At 768 updates
both transformers still lost on multiclass to just predicting context
frequencies. The 1.93M model barely improved over predicting the context
mean for regression. It benefited from correct pairing on 25 of 26
regression tables, but the mean difference from shuffling was only .00463.
This is weak evidence for useful transfer at this budget.

The 1.93M control below shows that the model can learn a task from context.
It does not establish that the mixed-task optimization is effective. First
hold the source stream and backbone fixed. Check learning over more unique
tables, then vary the optimization schedule one factor at a time. Compare
per-task training curves, label-shuffle gaps and the constant predictor on
the same validation inputs over multiple seeds. A second check with a wider
range of validation inputs is needed before freezing a learner. The present
evidence does not isolate a cause among data, task balance, learning rate,
depth or exposure.

### Positive control for the 1.93M network

In a separate experiment the model learned simple random sign rules.
Every input table appeared with both signs of the same rule, so a learner
that ignored context labels could never answer both correctly. On 40 fresh
feature draws with 32 queries each, the fraction correct under both rules
grew from 14.84% to 96.33% for binary decisions and from 37.73% to 96.72%
for regression signs. Regression magnitude is untested by this control.
These weights were kept separate from all mixture training.

To reproduce, use the same environment as above. The code creates one
CPU model and applies one update per pair of classification and regression
tables with both signs. The held-out check calls the existing
[sign control](../../../../scripts/mixture367/tabicl_controls.py).

```python
import torch
from statistics import fmean
from r0.modules.episodes import Feature, PredictorView, Row
from mixture367.tabicl_controls import sign_agreement
from mixture367.tabicl_train import build, objective

net = build(dict(task="shared", profile="small", seed=36701), "cpu")
opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
for step in range(257):
    if step:
        net.train()
        opt.zero_grad(set_to_none=True)
        for reg in (False, True):
            rng = torch.Generator().manual_seed(64000 + 2 * step + int(reg))
            x = torch.randn(128, generator=rng)
            rows = tuple(Row(str(i), (float(v),)) for i, v in enumerate(x))
            for sign in (-1, 1):
                y = tuple(float(v) if reg else ("a" if v < 0 else "b") for v in x * sign)
                view = PredictorView(
                    "regression" if reg else "binary",
                    (Feature("x", "continuous"),),
                    rows[:96],
                    y[:96],
                    rows[96:],
                    () if reg else ("a", "b"),
                    None if reg else "declared",
                )
                (objective(net(view), y[96:], "shared") / 4).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
    if step % 64 == 0:
        net.eval()
        with torch.inference_mode():
            for reg in (False, True):
                print(
                    step, reg, fmean(sign_agreement(net, seed, reg) for seed in range(48001, 48041))
                )
```

### Size and length checks

The 29.1M shared model completed two updates with 1,024 rows, then
validated, exported and reloaded on CPU. Training widths were 14 and 32.
Peak process RSS was 2.80 GiB. To reproduce, run the following command
with the same environment and a fresh output directory.

```bash
/usr/bin/time -v python -m mixture367.tabicl_train \
    --pool "$S1" --schedule-version 1 --mixture native --profile paper --out "$OUT/paper-1024" \
    --steps 2 --batch 1 --validation 4 --interval 2 \
    --context 768 --queries 256 --lr 0.0005
```

The 1.93M model also completed a single update and subsequent inference on
a 12-feature conditional task at each length below. Each ran in a separate
CPU process. Timing covers forward, loss, backward, clipping and AdamW.
The RSS measurement includes inference. These are single observations
during other local activity. They do not predict GPU throughput or qualify
10,240 × 512 training. The available S1 payloads have 4,096 rows each.

| Context | Queries | Step seconds | Process peak GiB |
|---:|---:|---:|---:|
| 3,072 | 1,024 | 5.65 | 1.37 |
| 7,680 | 2,560 | 22.85 | 2.65 |

```bash
for rows in 4096 10240; do
    python - "$OUT/small/inference.npz" "$rows" <<'PY'
import resource, sys, time
from pathlib import Path
import torch
from r0.modules import model
from mixture367.context_tasks import challenge
from mixture367.tabicl_train import objective

n = int(sys.argv[2])
net = model.load_tabicl(Path(sys.argv[1])).train()
view, y = challenge("conditional", 70001, 3*n//4, n//4)
opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
start = time.monotonic()
objective(net(view), y, "shared").backward()
torch.nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
opt.step()
elapsed = time.monotonic() - start
with torch.inference_mode():
    prediction = net.eval()(view)
assert len(prediction.values) == n//4 and torch.isfinite(prediction.values).all()
print(n, elapsed, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
PY
done
```

### Tracing the nearly constant predictions

We traced differences between the 32 queries within each table. For each
stage, divide the root mean square deviation from the mean query vector by
the root mean square activation. The table shows medians across the same
64 validation tables. Column measurements retain every feature. Row
measurements use the four CLS vectors. All rows fit in one row chunk for
these specific inputs.

| Model | Step | Last column block | Last row block | First ICL block | Final normalization |
|---|---:|---:|---:|---:|---:|
| 1.93M | 0 | .73350 | .33328 | .26128 | .20456 |
| 1.93M | 128 | .53494 | .10456 | .03589 | .01182 |
| 1.93M | 768 | .48327 | .11919 | .02655 | .00904 |
| 241K | 768 | .85681 | .32264 | .26345 | .22393 |

After 768 updates the 1.93M network still distinguishes queries in the
column stage. Relative variation drops through the row stage and falls
again in the first ICL block. The effect is visible before the prediction
head. These measurements locate the symptom. They cannot distinguish
shrinking absolute differences from growing common activations.

For classification we also measured the average total variation distance
from each query's probabilities to the mean probability vector within the
table. For regression we measured the standard deviation of query predictions
divided by the context standard deviation.

| Median across tables at 768 updates | 241K | 1.93M |
|---|---:|---:|
| Binary | .127807 | .000519 |
| Multiclass | .094307 | .000940 |
| Regression | .474736 | .006152 |

To inspect the same stages, export `S1` and `RUN` for one run from the
first two schedules above. Set `INIT=1` for its initialization. The trace
assumes a single row chunk and a fresh start. The check applies to these
specific 128-row schedules.

```python
import os
from pathlib import Path
from statistics import median

import torch

from mixture367 import mixture_schedule
from mixture367.tabicl_train import build, sample
from r0.modules import model

root, run = Path(os.environ["S1"]), Path(os.environ["RUN"])
state = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
spec = state["plan"]["spec"]
manifest = mixture_schedule.manifest(root, spec)
assert mixture_schedule.digest(manifest) == state["plan"]["schedule_sha256"]
net = model.load_tabicl(run / "inference.npz")
assert model.weight_fingerprint(net) == state["fingerprint"]
if os.environ.get("INIT") == "1":
    net = build(spec, "cpu").eval()
q = spec["queries"]


def measure(stage):
    def trace(module, inputs, output):
        if stage == "column":
            x = output[:, -q:].transpose(0, 1)
        elif stage == "row":
            x = output[-q:, :4]
        elif stage == "icl":
            x = output[0, -q:]
        else:
            x = output
        assert x.size(0) == q
        scale = x.square().mean().sqrt().clamp_min(1e-12)
        record[stage] = float(x.var(0, correction=0).mean().sqrt() / scale)

    return trace


net.column[-1].register_forward_hook(measure("column"))
net.row[-1].register_forward_hook(measure("row"))
net.icl[0].register_forward_hook(measure("icl"))
net.final_norm.register_forward_hook(measure("norm"))
records = []
with torch.inference_mode():
    for row in manifest["validation"]:
        record = {}
        view, _ = sample(root, row, spec["context"], q)
        pred = net(view)
        values = pred.values
        if view.classes:
            spread = (values - values.mean(0)).abs().sum(1).mean() / 2
        else:
            spread = values.std(correction=0) / pred.target_scale
        record[view.task_type] = float(spread)
        records.append(record)
for key in ("column", "row", "icl", "norm", "binary", "multiclass", "regression"):
    print(key, round(median(r[key] for r in records if key in r), 6))
```
