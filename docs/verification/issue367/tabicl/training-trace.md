# Read the training log without mistaking a spike for a trend

The four mixed recipes each ran with two seeds. The log shows a loss,
gradient norm and GPU memory on one line. Each describes a different
time span. Take this example from the matched equal run with seed 36701.

| Update | Training loss | Cross-entropy | Pinball loss | Gradient norm | Peak GiB |
|---:|---:|---:|---:|---:|---:|
| 4,992 | .425976 | .571238 | .121040 | 1.8363 | 8.524 |
| 5,000 | .425032 | .568832 | .120856 | **53.4180** | 8.524 |

## Three clocks

- **Training loss** averages the tables since the last validation, up
  to and including this update. At 4,992 that covers 1,968 table views.
  At 5,000 it covers 2,000. The per-task means refer to those same
  intervals. A smaller mean can coincide with a large gradient on one
  update. The next interval starts again at 5,001.
- **Gradient norm** describes just this update. Compute one norm per
  active predictor, before clipping. Log the larger value. Clip each
  predictor independently to a limit of 10 before updating its weights.
  That ceiling applies to its gradient. Muon then uses momentum and
  transforms the gradient direction. A norm of 53 does not describe
  the size of the change in the weights.
- **Peak GiB** is the high-water mark of allocated GPU tensor memory
  within the current worker. A flat value only tells us that the peak
  did not increase. The elapsed seconds measure the training loop in
  the current invocation. A continuation starts its own clock.

## Reconstruct the reported loss

The classification and regression figures measure different quantities.
The first is cross-entropy over ten class outputs. The second averages
pinball loss over 999 quantiles after normalizing the target. For the
row at 5,000 multiply each displayed mean by its table count.

```text
(1,358 × 0.568832 + 642 × 0.120856) / 2,000 ≈ 0.425032
```

Compute the same number from `classification_views`, `regression_views`,
`cross_entropy` and `pinball_per_quantile` in the trace CSV. Rounding
the component means can move the last digit. The two predictors take
their own task means for training. A combined number on the screen
does not determine the [gradient coefficients](training-weights.md).
Compare predictive skill on common validation problems to judge
progress across mixtures.

## Count the updates independently

In the instructor archive open `evidence/training/training-trace.csv`.
You can run this exercise with Python's standard library from the
archive root.

```python
from collections import Counter
import csv
from pathlib import Path

path = Path("evidence/training/training-trace.csv")
with path.open(newline="") as stream:
    samples = list(csv.DictReader(stream))

regular = [r for r in samples if int(r["step"]) % 16 == 0]
large = [r for r in regular if float(r["grad_norm"]) > 10]
print(len(regular), len(large))
print(Counter((r["condition"], r["seed"]) for r in large))
print(sum(int(r["max_features"]) > 64 for r in large))
print([r["grad_norm"] for r in samples if int(r["step"]) == 5000])
```

The regular sequence has 625 entries per run. It includes the final
update. The logger also prints updates 1 and 5,000. They fall outside
that sequence. The check removes work performed beyond the saved
checkpoint when a worker was interrupted. Each retained update can
appear only once per run.

**11 of 5,000** regular readings exceeded 10. Ten were in the first
256 updates. In 1,553 samples the widest table had more than 64 inputs.
None of those readings exceeded 10. The deliberately logged halfway
update lies outside this series. It gives a counterexample to any
claim that large norms occur only in narrow batches. The sample tells
us little about clipping on the other updates.

The original logs also contain 34 readings from work lost on
interruption. A further three messages on the Native-heavy run appear
twice consecutively, exactly as printed, including the timestamps.
The reader records both the source log digests and the affected steps
(9,808, 9,872 and 9,936). It counts each pair once. A different value
or a repeated step elsewhere in the saved sequence fails verification.

Across these eight runs, the largest logged GPU allocation peak was
**9.257 GiB**. These measurements concern 1,024-row views and the
current model. A full 4,096-row batch would need a separate measurement.

### The same four tables gave three different gradient norms

The largest sampled value, **157.3658**, was in the Native-heavy run at
update 7,584 of seed 36702. This batch had one binary problem with two
features and three regression problems with 32, 15 and 8 features.
All four table records, row windows, positions and output permutations
were identical in the three fixed substitutions. Matched equal logged
**0.2335** and History plus Nine-wide logged **0.7768**. An unusually
wide table cannot explain this event. Earlier training gave the three
runs different model states.

The Native-heavy model scored .44051 on the common synthetic monitor
at 7,500, .44069 at 8,000 and .44448 at 10,000. The spike alone gives
little reason to discard the batch. We do not have a pre-update gradient
for either individual predictor. A further diagnostic run could log
each predictor's norm separately on every update and save the exact
state immediately before repeating a suspicious batch.

**Check the example.** Run this from the same directory as the previous
exercise. Use the included Python reader to restore both the position
and the window, then compare the four records as complete objects.

```python
from pathlib import Path
from zipfile import ZipFile
import json
import sys

practice = Path("practice")
sys.path.insert(0, str(practice.resolve()))
import course_stream

files = [practice / "training-records.zip"]
files.extend((practice / "other-training-records").glob("*.zip"))
found = {}
for path in files:
    with ZipFile(path) as archive:
        receipt = json.loads(archive.read("recipe.json"))
        key = receipt["recipe"]
        if key in {"blend", "more", "pair"}:
            records = json.loads(archive.read("36702.json"))
            rows = course_stream.check(records, receipt["seeds"]["36702"])
            found[key] = course_stream.batch(rows, 7584)
assert found["blend"] == found["more"] == found["pair"]
for row in found["blend"]:
    print(row["task_type"], row["window"], row["sha256"][:12])
```

## Follow the validation score

Track the two largest halfway readings in the first seed on the
same balanced synthetic panel. Each score is the mean of the three
task means on 96 tables. The last column comes 5,000 updates later.

| Training data | Norm at 5,000 | 4,500 | 5,000 | 5,500 | 10,000 |
|---|---:|---:|---:|---:|---:|
| Matched equal | 53.4180 | .40510 | .40874 | .41771 | .44415 |
| Native-heavy | 81.2555 | .41311 | .41929 | .41675 | .44719 |

One score rose at 5,500 and the other dipped. Both finished above
their halfway scores. The logs show no lasting collapse here. They
cannot tell us which predictor produced those pre-clipping norms,
attribute them to a particular column, or measure what would have
happened without clipping.

## Reproduce the checks

Use the full research checkout and the original local worker logs.
The [reader](training_trace.py) checks the selected index against the
submitted schedule, reconstructs the loss from table counts at every
sample, checks each 500-update window against the final checkpoint
history and links it to the [verified trajectories](course_runs.py).
The [summary](training-trace.json) records the digests of the local
logs, trajectories and CSV. Progress lines are operational evidence
and lack the full state needed to replay an optimizer update.

```sh
python -B "$DOC/training_trace.py" --root "$OUT" --out "$OUT/new-trace"
cmp "$OUT/new-trace/training-trace.json" "$DOC/training-trace.json"
```
