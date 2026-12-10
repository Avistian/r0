# Colab Drive persistence and runtime replacement

This user-started walkthrough is separate from the successful v2 learning packet.
It uses 64 CPU updates total, offline tracking, and the original source pin. Do not
rerun the GPU acceptance packet. A clean checkpoint followed by runtime replacement
checks persistence and resumed updates; it does not simulate a crash during a write.

## Before disconnecting

Open `notebooks/training-v2.ipynb` and execute only its installation cell, pinned to
`380aa3e9bcde9741de4f18e212f2274b1ec92119`. Add and run this cell:

```python
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

from google.colab import drive
from r0.modules.training import TrainingConfig, run_training

drive.mount("/content/drive")
out = Path("/content/drive/MyDrive/r0-training") / (
    "persistence-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
)
out.mkdir(parents=True, exist_ok=False)
settings = dict(
    seed=32, max_steps=64, max_wall_seconds=300, max_memory_gib=8, device="cpu", tracking="offline"
)
(out / "training-config.json").write_text(
    json.dumps(dict(version=1, mode="train", training=settings))
)
before = run_training(TrainingConfig(**settings), out, stop_after=32)
assert before["status"] == "PASS" and before["steps"] == 32, before
checkpoint = Path(before["checkpoint"])
receipt = dict(
    run=before,
    checkpoint_hashes={
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in checkpoint.iterdir()
        if p.is_file()
    },
)
(out / "before-disconnect.json").write_text(json.dumps(receipt, indent=2))
print("SAVE THIS PATH:", out)
print(json.dumps(before, indent=2))
```

Save the printed path outside the runtime. In Colab, choose **Disconnect and delete
runtime**. Reconnect, rerun only the same notebook installation cell, then execute
the following cell with the saved path. Do not execute the first training cell again.

## After reconnecting

```python
import hashlib
import json
from pathlib import Path

from google.colab import drive
from r0.modules.cli import train_document

drive.mount("/content/drive")
out = Path("PASTE_THE_SAVED_DRIVE_PATH_HERE")
receipt = json.loads((out / "before-disconnect.json").read_text())
before = receipt["run"]
for relative, expected in receipt["checkpoint_hashes"].items():
    assert hashlib.sha256((out / relative).read_bytes()).hexdigest() == expected

after = train_document(out / "training-config.json", out, out)
assert after["status"] == "PASS" and after["steps"] == 64, after
assert after["run_id"] == before["run_id"]
assert after["attempt_id"] != before["attempt_id"]
assert after["budget"]["identity"] == before["budget"]["identity"]
assert before["budget"]["updates"] == 32 and after["budget"]["updates"] == 64
result = dict(
    status="PASS",
    checkpoint_hashes_survived=True,
    run_id=after["run_id"],
    before_attempt=before["attempt_id"],
    after_attempt=after["attempt_id"],
    before_steps=32,
    after_steps=64,
    budget_identity=after["budget"]["identity"],
    physical_updates=64,
    scope="Drive checkpoint read and resume after user-reported runtime replacement",
)
(out / "hosted-persistence.json").write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2))
```

Send the printed receipt and confirm that the runtime was deleted between cells.
A package/source mismatch or failed assertion is a failed walkthrough; preserve the
run and error rather than changing the budget, checkpoint, or expected result.
Local execution of these cells can validate the procedure but cannot establish
Google Drive durability. This walkthrough remains pending until user execution.
