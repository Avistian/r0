# Which examples actually reach the optimizer?

The [four selected populations](matched-selection.md) specify 40,000 slots
across four recipes. The [publication audit](matched-publication.json)
checks the model inputs obtained by opening the files, decoding columns
and outputs and constructing the four disjoint views of every table.
Reusing checks for identical payloads with the same class order left
17,809 distinct cases. Repeating a table under another class permutation
requires a new check.

Each recipe supplies 40,000 training views. Each view has 768 labeled rows
and 256 query rows. That gives 30,720,000 labeled rows and 10,240,000
query targets per run. Counts below describe the examples once. The second
seed sees the same examples in a different order.

| Views per run | Matched equal | Matched Native | History and Nine | Challenger |
|---|---:|---:|---:|---:|
| Binary | 13,336 | 13,336 | 13,336 | 13,336 |
| Multiclass | 13,332 | 13,332 | 13,332 | 13,332 |
| Regression | 13,332 | 13,332 | 13,332 | 13,332 |
| Explicit categories | 28,888 | 28,888 | 28,888 | 28,652 |
| Missing inputs | 7,488 | 7,488 | 7,516 | 4,392 |
| More than 64 inputs | 3,576 | 3,576 | 3,656 | 3,416 |
| Category in queries absent from context | 7,951 | 7,982 | 8,065 | 6,133 |
| Over 256 levels in one context column | 122 | 122 | 122 | 65 |

### Count the actual minority labels

The denominator here is the 13,336 binary views in each recipe.
Minority frequency is computed in the 768 context rows of each view.
The physical selection counted minority labels in 3,072 rows. One
physical table can yield windows on either side of the threshold.

| Binary views per run | Matched equal | Matched Native | History and Nine | Challenger |
|---|---:|---:|---:|---:|
| With categorical predictors | 10,092 | 10,092 | 10,092 | 10,148 |
| Minority under 20% | 6,540 | 6,536 | 6,455 | 6,907 |
| Minority under 10% | 3,395 | 3,395 | 3,375 | 3,703 |
| Minority under 20% and categorical predictors | 4,888 | 4,884 | 4,811 | 5,147 |
| Missing inputs | 3,376 | 3,376 | 3,376 | 2,360 |
| More than 64 inputs | 1,148 | 1,148 | 1,192 | 1,308 |

For comparison the two previous control draws together delivered only
32 views with both minority share below 20% and categorical inputs in
7,092 binary views. The [first two audits](task-inputs.md) count
explicitly typed inputs. Some earlier numerical representations also
carry category information. The [performance comparison](matched-plan.md)
tests the entire population change.

## Rebuild and verify the four inputs

Run these commands in the repository using the project environment.
Start after [selecting the draws](matched-search.md). Keep the original
source and validation banks read-only. Use a fresh output directory for
the selection and its derivatives. The old control's retained validation
reports must be present in the corresponding experiment directory.

```bash
set -euo pipefail
export DOC=docs/verification/issue367/tabicl
export PYTHONPATH="$PWD/scripts/mixture366:$DOC:$PWD/scripts/mixture367:$PWD/scripts:$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SEAL=85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611
jobs=e85034415afc4a289709b4e58cad04e179816bd47a588415f3cc8838a949b6cf
python -P "$DOC/matched_publish.py" make --root "$OUT" --pool "$S1" --digest "$SEAL"
echo "$jobs  $OUT/selected/jobs.json" | sha256sum --check
for rank in 0 1 2 3
do
  python -P "$DOC/matched_publish.py" check --root "$OUT" --digest "$jobs" \
    --parts 4 --rank "$rank"
done
python -P "$DOC/matched_publish.py" finish --root "$OUT" --digest "$jobs" --parts 4
cmp "$DOC/matched-publication.json" "$OUT/selected/audit.json"
```

The [publisher](matched_publish.py) verifies each source digest,
reuses immutable local files and checks four partitions separately.
Each entry goes through the training adapter. The checks include query
vocabulary, finite packed values, missing-value locations, row identities
and class-order consistency. The final pass reconciles per-task
observations with the whole-population counts before issuing receipts.

### Check the exact archive

The synthetic payload has 10,000 training tables, 160 validation tables
and two JSON indexes. No development data or weights are included.
[Fixed names and timestamps](../../../../scripts/mixture367/typed_bundle.py)
make byte comparisons possible. The limits are 16 MiB per payload and
less than 12 GiB per archive. Use one temporary extraction at a time
when free disk space is limited.

| Name | Bytes | Pinned identity |
|---|---:|---|
| `blend` | 11,083,995,133 | [Matched equal](../../../../scripts/mixture367/blend-pins.json) |
| `more` | 11,108,840,765 | [Matched Native](../../../../scripts/mixture367/more-pins.json) |
| `pair` | 11,146,345,071 | [History and Nine](../../../../scripts/mixture367/pair-pins.json) |
| `search` | 11,995,360,566 | [Challenger](../../../../scripts/mixture367/search-pins.json) |

```bash
for mix in blend more pair search
do
  pool="$OUT/selected/$mix"
  archive="$OUT/$mix-10000.zip"
  python -m mixture367.typed_bundle --pool "$pool" --out "$archive" > "$OUT/$mix-pack.log"
  tail -n 1 "$OUT/$mix-pack.log" > "$OUT/$mix-pins.json"
  cmp "$OUT/$mix-pins.json" "scripts/mixture367/$mix-pins.json"
  python - "$pool" "$archive" "$OUT/$mix-pins.json" <<'PY'
import hashlib
import sys
import tempfile
from pathlib import Path
from mixture367 import typed_bundle, typed_remote

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

pool, archive, record = map(Path, sys.argv[1:])
pin = typed_remote.read_pins(record)
assert archive.stat().st_size == pin["size"]
with tempfile.TemporaryDirectory() as work:
    restored = Path(work) / "restored"
    typed_bundle.stage(archive, restored, pin["index"], pin["archive"])
    files = [p.relative_to(restored) for p in restored.rglob("*") if p.is_file()]
    assert len(files) == pin["files"] + 2 == 10162
    for name in files:
        assert sha(restored / name) == sha(pool / name)
PY
  python -P "$DOC/matched_exposure.py" --root "$OUT" --seal "$SEAL" --name "$mix"
done
```

The [schedule comparison](matched_exposure.py) first aligns the training
slot, task type, class order and window ID at all 40,000 positions per
seed. It checks each 500-update interval and the number of updates to
each model against the [graph baseline](graph-results.md). In seed A
the classifier has 9,873 updates and the regressor 8,058. In seed B the
counts are 9,880 and 8,058. Both predictors can update within a batch.

### Exercise the launcher without a reservation

Each dry run checks the actual training views using the pinned schedule.
Compare the resulting `training_views` with the corresponding `coverage`
in the schedule report. The SHA-256 values for the archive, schedule and
physical index must also agree. Run from the revision with the four pins.
The shared default ceiling remains $65. The approved $250 ceiling applied
to this study alone. No dry run can reserve a GPU.

```bash
for mix in blend more pair search
do
  for letter in a b
  do
    condition="v2-$mix-$letter"
    python -m mixture367.modal_reference --pool "$OUT/selected/$mix" \
      --typed-archive "$OUT/$mix-10000.zip" --condition "$condition" \
      --cumulative-limit-usd 250 > "$OUT/$condition-dry-run.json"
  done
done
```

For a submitted run, the launcher rechecks the inputs, approved workspace,
per-attempt limit and cumulative ledger. It independently hashes a private
copy of the synthetic archive for the
[local-file mount](https://modal.com/docs/guide/images#add-local-files-with-add_local_dir-and_add_local_file).
The client can release that temporary copy after the provider accepts the
call and the client saves its identifier. The source archive stays available for
recovery. The worker verifies the mounted archive, validates the extracted
files and checks the regenerated schedule before training.

Use the [retained evidence procedure](graph-probe.md) with the matching
training directory `$OUT/selected/$mix` and the 5,000- and 10,000-step
exports. Use the already verified per-seed schedule reports from
`matched_exposure.py` in place of `graph_exposure.py`. The [scoring
code](matched_scores.py) checks their identities against training, local
checkpoint replay and query evaluation.
