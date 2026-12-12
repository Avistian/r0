# Replay a result

Run from the checkout with an existing verification environment. Use a fresh
directory so the training budget and earlier records remain intact.

```bash
root=$(mktemp -d)
make smoke SMOKE_OUT="$root/train" &&
make eval-smoke SMOKE_OUT="$root/train" EVAL_OUT="$root/eval"
cat "$root/eval/scores.txt"
```

The dev suite uses three controlled episodes at seed 34001, four queries each.
The regression estimate is the decoded median. Classification uses model
probabilities without repair. The evaluation clock covers generation and
inference per task, excluding model loading, training, scoring and disk writes.
The checkpoint manifest binds both tensor and state bytes. The training
environment includes the training source digest. The Git revision identifies
the evaluation checkout HEAD. Use clean checkouts for review. These synthetic
mechanics checks carry no milestone, source fidelity or spending authority.

For the committed hand-worked fixture, the two inputs are 1 and 2, the model
doubles each, and both targets are 3. Predictions are stored in reverse ID
order. Reconstruct the tiny fixture checkpoint locally and verify the external
pin. No release or measured bill is implied by these illustrative values.

```bash
python3 scripts/run_check.py python - <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory
from r0.modules.leaderboard import replay_record
with TemporaryDirectory() as tmp:
    checkpoint = Path(tmp) / 'weights'
    checkpoint.write_bytes(b'fixture slope=2\n')
    protocol = dict(version=1, split='fixture', query_ids=['a','b'],
                    task='regression', classes=[], metric='mae')
    print(replay_record(Path('results/runs/fixture-34.json'),
        '418139d93e1d442a6da1477f488b0e77e9557f79935717770c585fd7c20a7499',
        protocol, checkpoint))
PY
```

Expect MAE and RMSE of 1. Use save_record with the same evidence schema
for new completed results. Each file holds one task and attempt. Pin its
returned SHA-256 outside the record. For experiments supply the release asset
location and its SHA-256, keep weights out of Git, and use only redistributable
query evidence. Replay checks stored predictions and scoring, without retraining.
