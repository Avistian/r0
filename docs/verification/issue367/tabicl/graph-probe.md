# A paper-size check on the new synthetic graphs

The [small-scale experiment](graph-training.md) and this experiment
share the same 10,000 synthetic tables. Compare checkpoints after 5,000
and 10,000 updates in both experiments. Use the
final step for comparisons. Compare each seed with its corresponding
[paper-size control](window-results.md), using one prediction per task,
the same 48 local development datasets and task-balanced paired
differences with 95% bootstrap intervals. Check the three task means,
the categorical and numeric subsets and the independent synthetic
mechanisms. This exploratory comparison follows earlier analyses on
the development panel. It cannot confirm performance on protected data.

## Conditions and cost

Each condition starts from the original initialization for its seed.
The [new input path](../../../../scripts/mixture367/typed_remote.py)
preserves the original 10,000-update schedule, architecture, optimizer,
loss, 768 labeled rows, 256 query rows and batch size of four.
One run sees 40,000 views containing 10,240,000 query targets.
Four views of one table have disjoint rows. Each task uses a separate
classification or regression transformer. Changing the source mix also
changes the task mix, widths and explicit feature types.

The new sources have at most 64 features. Request up to 5,000 updates
per segment and retain a training checkpoint every 500 steps, including
the optimizer and history. Each segment has the same 1,800 second worker
limit, 2,100 second function timeout and one A100 as the earlier probes.
A timeout can leave a partial checkpoint and require another reservation.
Recheck the original schedule and ledger on any continuation.

All probes must cost less than $2 each under the existing reservation
model, including setup, artifacts and idle time. The shared #367 ledger
defaults to a $65 cumulative limit. The separately authorized $150
setting applies only to transformer probes. A dry run neither authorizes
nor reserves any spend. See [Modal pricing](https://modal.com/pricing)
and [egress accounting](https://modal.com/docs/guide/network-egress-billing).
The archive is an inbound transfer. Trained checkpoints and receipts
use the original evidence volume and artifact allowance.

## Reproduce the input checks offline

Assemble and audit [the exact pool](graph-training.md) first. Use a
fresh local output path. The [archive builder](../../../../scripts/mixture367/typed_bundle.py)
selects exactly 10,000 training files, 64 ordinary and 96 balanced
synthetic validation files, plus two canonical metadata records.
It checks each payload against the index and excludes unlisted files.
Compare the reported index with the audited training receipt. Reopen
and check the exact archive before publishing its four-field record
in `scripts/mixture367/typed-pins.json`. A missing record disables
both new conditions. Keep the synthetic archive out of version control.

```bash
python -m mixture367.typed_bundle --pool "$OUT/typed-10000" \
  --out "$OUT/typed-10000.zip" | tee "$OUT/pack-typed.log"
tail -n1 "$OUT/pack-typed.log" > "$OUT/typed-pins.json"
python - "$OUT" <<'PY'
import json
import sys
from pathlib import Path
from mixture367 import typed_bundle, typed_remote, typed_schedule

root = Path(sys.argv[1])
pool = root / "typed-10000"
receipt = json.loads((pool / "receipt.json").read_bytes())
pins = typed_remote.read_pins(root / "typed-pins.json")
assert pins["index"] == receipt["index_sha256"]
assert receipt["validation_sha256"] == typed_schedule.MONITORS
assert (root / "typed-10000.zip").stat().st_size == pins["size"]
typed_bundle.stage(
    root / "typed-10000.zip", root / "restored-typed", pins["index"], pins["archive"]
)
PY
```

With the pins committed and the same paths, run both local preflights.
The two reports must cover all 40,000 training views and the matched
synthetic validation examples. Check their schedule hashes against
the small-model input audit for the corresponding seed.

```bash
cmp "$OUT/typed-pins.json" scripts/mixture367/typed-pins.json
for letter in a b
do
  python -m mixture367.modal_reference --condition "v2-typed-$letter" \
    --pool "$OUT/typed-10000" --typed-archive "$OUT/typed-10000.zip" \
    > "$OUT/v2-typed-$letter-dry-run.json"
done
```

The provider rehashes a private copy before adding it as a
[local file](https://modal.com/docs/guide/images#add-local-files-with-add_local_dir-and-add_local_file).
The worker rechecks the digest, canonical headers, exact member list,
individual table bytes and reconstructed schedule, including on resume.
The only mounted volume is the existing evidence volume. No development
queries, real data, pretrained weights or test files enter the archive.
