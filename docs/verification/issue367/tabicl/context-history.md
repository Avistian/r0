# Follow the four training runs

The [plan](context-training-plan.md) specifies one extra pass on the
corrected draw. Each row below starts from its own 10,000-update
classifier and regressor. We retained one terminal measurement per
condition, 11 evaluations per run, and both sets of fixed synthetic
monitoring tasks. No run needed a continuation.

| Schedule | Seed | Stage data (s) | After staging (s) | Peak allocated GiB | Synthetic start | Synthetic end |
|---|---:|---:|---:|---:|---:|---:|
| Fixed | 36701 | 36.18 | 1,210.57 | 9.06 | .44711 | .44960 |
| Fixed | 36702 | 33.94 | 1,337.75 | 9.05 | .44447 | .44457 |
| Varied | 36701 | 34.47 | 1,513.73 | 27.16 | .44711 | .44785 |
| Varied | 36702 | 33.59 | 1,619.85 | 26.36 | .44447 | .44467 |

Both pairs used the A100 worker and BF16 computation. The varied
schedule doubles the number of labeled positions, up to 3,072 labels
per table. It took **23% more time after staging** on average and
used **2.95 times the peak allocated GPU memory** when comparing the
means across seeds. The worker measures elapsed time from the end of
input staging until the device finishes the training run, including
initialization, evaluation and checkpoint work in that interval.
The [timer](../../../../scripts/mixture367/modal_reference.py) excludes
image building, uploading, queuing and evidence collection. Peak memory
is PyTorch's maximum allocated memory on the device. Allocator reserves,
host RAM and costs on a provider invoice are different quantities.

## Read the trajectory

The [44 rows](context-catalog/context-history.csv) use 96 balanced
synthetic validation tables. For each task, calculate the average over
four source groups. Give each task a third of the macro average. The
separate 64-table monitor also ran every 250 updates. At step zero each
of the four runs reproduced **both** monitoring results of the matching
parent exactly. Without this check a gain could reflect loading a
different checkpoint. The missing initial training loss means the first
update has yet to occur. Later entries summarize each preceding interval
of 250 updates or 1,000 tables.

Each pass consumed 10,000 tables and 2,560,000 query targets. A pair
shares query rows, outcomes, batches and table order. Fixed consumed
7,680,000 labeled positions per run. Varied consumed 15,360,000.
The changing mix of context sizes can change the difficulty of the
training questions. Use the fixed synthetic monitors to inspect learning,
and the separate development comparison for the decision. Curves on
synthetic data do not establish transfer to real tasks.

## Replay the measurements

To check the public [timing records](context-catalog/context-timing.csv)
and the history from this directory, run the following with Python.

```bash
python - <<'PY'
import csv
import hashlib
from pathlib import Path
from statistics import mean

def read(name, expected):
    path = Path("context-catalog") / ("context-" + name + ".csv")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError("the measurement table changed")
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))

times = read("timing", "4c6c7b45b37c580cbd149344f973aa5b4bb3ec7f74d0e3393b1016fd393940d0")
history = read("history", "ffcd1967d329aee48099ea1b5c7aafd10041a085a4edc6b28c00681b71bbf76c")
for key in ["seconds", "peak_gib"]:
    fixed, varied = [
        mean(float(t[key]) for t in times if name in t["condition"])
        for name in ["fixed", "varied"]
    ]
    print(key, fixed, varied, varied / fixed)
for row in times:
    curve = [p for p in history if p["condition"] == row["condition"]]
    if [int(p["step"]) for p in curve] != list(range(0, 2501, 250)):
        raise ValueError("missing checkpoint")
    print(row["condition"], curve[-1]["support"], curve[0]["macro"], curve[-1]["macro"])
PY
```

With the private run directories, the original ledger and the four
retained dry-run JSON reports at worker revision
`f60ed03044ada02335951a1ecb897fedc2e7beb5`, run the check below from the
repository root. Set `LEDGER` to the original reservation ledger and
`CHECKS` to the directory containing the four original dry runs.
Use the study's software environment. New dry runs from a different
commit carry a different source identity.

```bash
set -eu
DOC=docs/verification/issue367/tabicl
scratch=$(mktemp -d)
export PYTHONPATH="$PWD/$DOC:$PWD/scripts/mixture366:$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
python -BP "$DOC/context_history.py" --runs outputs/issue367-tabicl \
    --ledger "$LEDGER" --dry "$CHECKS" --out "$scratch/replay"
for table in context-history.csv context-timing.csv
do
  cmp "$scratch/replay/$table" "$DOC/context-catalog/$table"
done
```

This verifies the reservations, worker revision, parent fingerprints,
schedules, every returned file in each manifest, the checkpoint history
and the final weight fingerprints. The [first rejected upload](context-training-plan.md#first-source-upload)
is accounted for separately. A log-stream timeout while closing the last
application did not prevent the saved measurement or checkpoint from
being recovered and verified. Do not retry a completed call based on
that message.
