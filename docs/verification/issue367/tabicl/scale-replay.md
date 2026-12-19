# Follow a new training table from generation to evaluation

This is the offline procedure for the [new problem study](scale-plan.md).
The [preparation guide](scale-sampling.md) covers the request streams
and rejection logs. Work from the repository root in the verified
environment. The examples below use local files only. Keep the reservation
file, original rows, archives, per-query scores and model weights private.

## 1. Verify the input ledgers

The original 10,000 tables came from **one** selection. Being absent
from that index is necessary but insufficient. Another file may be a
masked presentation of the same table, or the same graph may occur in
a different family. Preserve the original family assignment. Compare
the source, episode, serialized file and labeled selection key.

For each completed partition or regression block, check the successful
exit and the SHA256 printed by each process against the saved bytes.
Use the following layout in `INPUTS`. Use `binary-0`, `binary-1` and
`binary-2` for the binary partitions. Use `surplus` and names such as
`history-110` and `nine-wide-111` for regression. Include whole
blocks in the order specified by the [stopping rule](scale-sampling.md).
Exclude the pilot.

| File | Contents |
|---|---|
| `NAME.jsonl` | Complete measurement file, including refusals |
| `NAME.origins.jsonl` | Regression only, including surplus. Complete source reconstruction |
| `pins.json` | For each name store `source` and `measured` digests |
| `locations.json` | Private map from the same names to paths |

For binary, `source` covers the generation ledger `selection.jsonl`
and `binary` in the path map names its parent directory. For regression,
`source` covers the origin ledger. Set `proof` to that file and
`block` to the directory containing the receipt, ledger and selected
payloads. For surplus omit `block`. Use absolute local paths. Save
`pins.json` with sorted keys, compact JSON separators and no trailing
newline. Set `PIN` to the verified digest of this file.

## 2. Select members before assigning positions

Set `BANK` to the original coverage search directory, `S1` to the
five original training arms and `LIBRARY` to the split library.
Set `RUNS` to the directory containing `identity` and the separate
`paper-*` runs. Choose a new private working directory `WORK` on
the same filesystem as the original tables, validation panels and
new binary files. The publisher verifies their bytes and creates
hard links so it can reuse the files without duplicating them.

```bash
set -eu
umask 077
DOC=docs/verification/issue367/tabicl
ROOT="$RUNS/identity"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/$DOC:$PWD/scripts/mixture366:$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
python -BP "$DOC/check_scale_draw.py" --root "$ROOT"
python -BP "$DOC/check_scale_views.py" --root "$ROOT"
for copy in first second
do
  python -BP "$DOC/scale_freeze.py" --root "$ROOT" --bank "$BANK" \
    --inputs "$INPUTS" --pin "$PIN" --out "$WORK/$copy"
done
SELECT="$WORK/first"
for file in decision.json index.json observations.json profiles.csv
do
  cmp "$SELECT/$file" "$WORK/second/$file"
done
sha256sum "$SELECT/decision.json"
```

Check both printed decisions and compare the digest to the retained
decision. Stop on any violation. Set `DECISION` to that digest.
The [balance audit](scale_balance.py) builds the distance matrix
again without selection priorities. It checks all 51 assignments
against the minimum and computes the exact mean distance of a random
permutation within each cell.

The `old_coordinate_*` and `new_coordinate_*` columns describe
the inputs to the distance calculation. They use log₂ width, the
categorical fraction, probe improvement clipped to [−.5, 1] with
unavailable values at −.5, minority share with unavailable values at
zero and the missing fraction. Use the binary rows to describe class
imbalance. The pooled minority coordinate includes zeros from other
tasks. Distance contributions multiply these differences by 1, 4,
5, 8 and 8 respectively.

Take one cell with four old and four new tables. Every new table
must be used once. Any sum of penalties that depends only on the
new tables is constant across the 24 permutations. This lets us verify
the minimum by omitting those penalties. Each possible old and new
pair occurs in six permutations. So the mean of the 16 pairwise
distances is also the expected distance per position. The same
argument applies to larger cells. The audit uses this calculation
without enumerating the permutations.

```bash
python -BP "$DOC/scale_balance.py" --root "$ROOT" --selection "$SELECT" \
  --digest "$DECISION" --out "$WORK/balance.csv"
POOL="$WORK/pool"
python -BP "$DOC/scale_publish.py" --root "$ROOT" --selection "$SELECT" \
  --digest "$DECISION" --inputs "$INPUTS" --locations "$INPUTS/locations.json" \
  --pool "$S1" --library "$LIBRARY" --out "$POOL"
BUNDLE="$WORK/new.zip"
python -BP -m mixture367.typed_bundle --pool "$POOL" --out "$BUNDLE"
chmod 0400 "$BUNDLE"
```

The archive contains 10,000 training tables, 160 validation tables
and two indexes. Before admission, verify all archive members against
the selected index and original validation panels. Compare the output
index, file count, byte size and archive checksum to the published
bundle entry. On a constrained backing volume, use the publisher's
`--volume` option and allow space for the separate uncompressed archive.

## 3. Prove what each learner will see

Set `LEDGER` to the shared reservations and `CHECKS` to a new directory.
First reconstruct both schedules independently of the training reader.
For the same seed the two policies must have identical questions, targets
and order. The labeled-row digests differ. Across banks compare the slot
and class traces and the 2,950 binary graph positions. Input hashes
must change because the problems are different.

```bash
mkdir "$CHECKS"
for letter in a b
do
  seed=36701
  if test "$letter" = b
  then seed=36702
  fi
  parent="$RUNS/paper-v2-search-repeat-$letter"
  while test -d "$parent/continuation"
  do parent="$parent/continuation"
  done
  python -BP "$DOC/scale_views.py" --pool "$POOL" --ledger "$LEDGER" \
    --parent-index "$ROOT/repeat/selected/search-repeat/index.json" \
    --decision "$SELECT/decision.json" --digest "$DECISION" --run "$parent" \
    --seed "$seed" --out "$CHECKS/views-$letter.json"
done
```

The [replacement record](../../../../scripts/mixture367/replacement.py)
binds the verified archive, schedules, four audits and both starting
runs. Use the exact paid revision for the following local dry runs.
A missing binding must prevent admission. The read lease requires
an owned, single-link, mode 0400 Linux archive under exclusive control.

```bash
for letter in a b
do
  parent="$RUNS/paper-v2-search-repeat-$letter"
  while test -d "$parent/continuation"
  do parent="$parent/continuation"
  done
  for policy in fixed varied
  do
    key="v2-new-$policy-$letter"
    python -BP -m mixture367.modal_reference --condition "$key" \
      --pool "$POOL" --start-from "$parent" --ledger "$LEDGER" \
      --typed-archive "$BUNDLE" --link-readonly-archive \
      --cumulative-limit-usd 250 > "$CHECKS/$key.json"
  done
done
```

Compare each dry report to the independent `views` file. Set
`REVISION` to the full training commit.

```bash
python -BP - "$CHECKS" "$DECISION" "$REVISION" <<'PY'
import json
import re
import sys
from pathlib import Path
from mixture367 import context_probe, modal_reference, replacement
from mixture367.mixture_schedule import digest

if not __debug__:
    raise RuntimeError("run with assertions")
folder, decision, revision = sys.argv[1:]
assert re.fullmatch("[0-9a-f]{40}", revision)
bundle = replacement.archive()
strata = set()
for seed, letter in ((36701, "a"), (36702, "b")):
    proof = json.loads((Path(folder) / f"views-{letter}.json").read_bytes())
    assert proof["decision"] == decision
    assert proof["seed"] == seed
    assert proof["index"] == bundle["index"]
    assert proof["origin"] == replacement.PARENTS[seed]
    strata.add(proof["binary_slots"])
    inputs = proof["inputs"]
    assert inputs == replacement.PINS[seed]
    for policy in ("fixed", "varied"):
        name = replacement.condition(seed, policy)
        dry = json.loads((Path(folder) / (name + ".json")).read_bytes())
        assert dry["revision"] == revision
        assert dry["typed_archive_sha256"] == bundle["archive"]
        assert dry["publications"]["typed"] == bundle["index"]
        assert dry["seed"] == seed
        assert digest(dry["context_parent"]) == proof["origin"]
        assert dry["training_views"] == proof["counts"][policy]
        assert dry["query_sha256"] == inputs["queries"]
        assert dry["support_sha256"] == inputs[policy + "_support"]
        assert dry["schedule_sha256"] == inputs[policy]
        assert dry["audit_sha256"] == proof["audits"][name]
        checks = context_probe.paired_dry_runs(Path(folder), dry, modal_reference.spec)
        assert checks == replacement.AUDITS
        print(name, dry["audit_sha256"])
assert len(strata) == 1
PY
```

These are local checks. The
[allowance and recovery rules](scale-plan.md#four-new-runs-at-most-plus-interruption-allowance)
still apply.

## 4. Freeze completed runs before opening scores

Use the terminal
directories of each training attempt, including all continuations.
If Varied is incomplete, use only Fixed and add `--fixed-only` to
the audit arguments. Keep all four dry reports. The audit checks the
ledger and all four directories twice, records incomplete attempts
and refuses to omit a finished pair. A completed single Varied seed
is retained without scoring it. If Fixed is incomplete, do not compute
the primary contrast.

```bash
audit=(--runs "$RUNS" --ledger "$LEDGER" --dry "$CHECKS" --revision "$REVISION")
python -BP "$DOC/scale_audit.py" "${audit[@]}" --out "$WORK/frozen"
python -BP "$DOC/check_scale_results.py"
```

Record the printed `runs.json` checksum as `FROZEN` before scoring.
For each complete condition follow the [private prediction replay](context-training-results.md#rebuild-from-private-predictions)
through both calls to `tabicl_transfer`, with keys of the form
`v2-new-fixed-a`. Choose the last complete directory in any
continuation chain. Use `SCORES` for the private prediction directory
and `TABLES` for the same 48 local development datasets.

```bash
python -BP "$DOC/scale_audit.py" "${audit[@]}" --out "$WORK/analysis" \
  --frozen "$WORK/frozen/runs.json" --digest "$FROZEN" \
  --scores "$SCORES" --tables "$TABLES"
```

The program authenticates the checkpoints again and compares every
prediction to its question. It checks that the original parent and
released predictor recover their earlier diagnostics. It exports only
new error and diagnostic rows. Use the two printed digests in that
order as `ERRORS` and `DIAGNOSTICS` to replay the decision without
the source datasets or weights.

```bash
python -BP "$DOC/scale_results.py" "$WORK/analysis" \
  --errors "$ERRORS" --diagnostics "$DIAGNOSTICS"
```
