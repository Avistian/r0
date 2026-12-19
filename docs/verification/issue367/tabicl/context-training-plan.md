# Does training at several context sizes improve the selected learner?

The [corrected draw](context-replay.md) reached .32838 at 5,000 updates
and .34911 at 10,000. The released single predictor scored .43225.
The model saw exactly 768 labeled rows in every training table. Of the
48 development datasets, 29 provide 3,072 labels. The remaining 19
provide between 448 and 1,536. We designed this follow-up after
examining the earlier results. It cannot change the mixture decision,
establish a held-out result or settle the original operator gate.

## One additional pass over the selected bank

Use both final pairs of task-specific weights from the context-only
repeat of `g35-native-b1-h0-m6`. Each seed has its own classifier and
regressor. Use exactly one for any given table. Start a **new** cosine
schedule with fresh Muon state for both conditions. Use the same
training code, loss, batch of four tables, BF16 computation and clipping
limit of 10. Set the peak rate to 0.0001 and run 2,500 updates. Retain
step zero and check the same two fixed synthetic validation sets every
250 updates at the original 768 labels and 256 queries.

Use all 10,000 physical training tables **once more**, including every
wide table. No new table or row enters training. For each seed, shuffle
the physical table order from the original first pass with an independent
NumPy stream seeded by `[36791, seed]`. Draw one of the four original
windows per table from that stream after shuffling. Keep that window's
256 query rows and labels, original order of features and original class
mapping in both conditions. Neither development nor monitoring tables
enter this pass. The two conditions for a given seed start with identical
weights and see identical query targets in identical batches.

| Training condition | Updates at 768 labels | At 1,536 | At 3,072 | Labeled positions | Query targets |
|---|---:|---:|---:|---:|---:|
| Fixed | 2,500 | 0 | 0 | 7,680,000 | 2,560,000 |
| Varied | 1,250 | 625 | 625 | 15,360,000 | 2,560,000 |

In the varied condition use a separate stream seeded by `[36792, seed]`
to permute the four lengths (768, 768, 1,536, 3,072) independently in
every four consecutive updates. One length applies to all four tables
of an update. For the middle length add the next labeled partition,
wrapping from partition three to zero. At the longest length use the
entire original labeled partition set. Sort by original position.
Never promote a query to the labeled set. Match target exposure and
optimizer updates. Measure the extra time and memory separately.
The contrast includes the cost and benefit of additional labeled rows.

## Decide from four complete runs

1. Verify parent fingerprints, table IDs, partitions, class mappings
   and every query target before the first paid run. Withheld query
   outcomes cannot determine the table order, window or context size.
2. Run the fixed pair and varied pair under the same reservation ledger.
   Keep the existing per-call ceiling below USD 2, including startup,
   shutdown and artifacts. Keep the cumulative gross ceiling at USD 250
   including earlier work and interrupted calls. Require room for ten
   calls before starting. Never retry automatically. An incomplete
   comparison remains inconclusive.
3. On the original 48 development datasets run the unmodified inference
   path. Use the same labeled rows, query order and vocabulary as the
   repeat. Keep preprocessing, temperature and one predictor per task
   fixed. Never train on real data. Compare scores after prediction.
4. The primary contrast is varied minus fixed after 2,500 updates.
   Average symmetric skill within each task and then over the three
   tasks and two seeds. Pair by seed and dataset. Resample datasets
   within task 10,000 times with seed 36709 and keep both seeds together.
   Report the 95% interval, both seed differences and the task means.
   Call the varied schedule useful for further development if the mean
   gain reaches .005, both seeds improve, no task loses more than .02
   and the paired interval excludes zero.
5. For each condition compare the new predictor with its own starting
   point. Apply the same guard, widening the two secondary intervals
   to 97.5% each. Also give the gap to the released reference, the long
   and shorter context results, minority recall and specificity on the
   16 imbalanced binary datasets, and regression interval coverage.
   If a schedule cannot improve the starting model reliably, keep the
   10,000-update checkpoint as the working reference.

The .005 criterion is for this exploratory training question only.
The [original #367 gate](../decision.md) and its spending rules stay
unchanged. This comparison cannot separate reuse of previously
supervised targets from training on new data. It measures the extra
pass under the specified conditions.

## Reproduce the context counts

The [training record](context-history.md) includes all four completed
runs and the measurements of elapsed time and peak device memory.
The [development results](context-training-results.md) apply the rule
above to the four final predictors and report the remaining gap.

The counts come from the labeled partitions of the 48 local development
datasets. Each of the two scored reports has one row per dataset. Keep
the reports local and match them to the digests in the [repeat
record](context-catalog/repeat-results.json). The counts agree across
seeds. The addition 20 + 2 + 7 gives the group of 29. The other
9 + 5 + 5 datasets give the group of 19.

| Task | At 3,072 | Labeled rows in the shorter partitions |
|---|---:|---|
| Binary | 20 | 448, 460, 600, 632, 900, 1,033, 1,344, 1,440, 1,536 |
| Multiclass | 2 | 538, 608, 811, 1,019, 1,536 |
| Regression | 7 | 544, 618, 802, 901, 922 |

From the repository root with the two retained development reports, run

```bash
OUT=outputs/issue367-tabicl/identity DOC=docs/verification/issue367/tabicl python - <<'PY'
import hashlib
import json
import os
from pathlib import Path

if not __debug__:
    raise RuntimeError("context verification requires Python assertions")

reports = Path(os.environ["OUT"])
catalog = Path(os.environ["DOC"]) / "context-catalog/repeat-results.json"
digests = json.loads(catalog.read_bytes())["reports"]
for letter in "ab":
    name = "paper-v2-search-repeat-" + letter
    raw = (reports / (name + "-dev.json")).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digests[name]["10000"]
    rows = json.loads(raw)["rows"]
    for task in ("binary", "multiclass", "regression"):
        sizes = [r["context"] for r in rows if r["task"] == task]
        print(task, sizes.count(3072), [n for n in sizes if n < 3072])
PY
```

## Check the four inputs without starting a worker

The two original runs are the last completed directories under
`paper-v2-search-repeat-a` and `paper-v2-search-repeat-b`. The inputs
are the original synthetic bank, local reservation ledger and model
exports from those runs. Keep the ledger, source files, private run
identifiers and exports outside Git.

[The independent replay](context_inputs.py) starts from the original
first 10,000 table addresses. It uses the original episode reader and
coverage counters. It reconstructs the table order, window choices,
class order, labeled rows and query stride without calling the new
schedule builder or window reader. For classification it uses Python's
stable sort of the shuffled positions by label before dealing four
partitions. It hashes the ordered query IDs with their targets and
class names, and hashes the labeled IDs with their labels separately.
This checks every position even when two rows have identical features.

Given the retained local inputs, run the following from the repository
root in the verification environment. Set `LEDGER` to the shared
reservation file. These commands produce local files and make no
provider calls.

```bash
set -eu
: "${LEDGER:?path to the authorized local reservation file}"
DOC=docs/verification/issue367/tabicl
ROOT=outputs/issue367-tabicl
POOL="$ROOT/identity/repeat/selected/search-repeat"
BUNDLE="$ROOT/identity/repeat/search-repeat-10000.zip"
CHECKS=$(mktemp -d)
export PYTHONPATH="src:scripts:scripts/mixture367:$DOC"
for letter in a b
do
  seed=36701
  if test "$letter" = b
  then seed=36702
  fi
  parent="$ROOT/paper-v2-search-repeat-$letter"
  while test -d "$parent/continuation"
  do parent="$parent/continuation"
  done
  python -BP "$DOC/context_inputs.py" --pool "$POOL" --ledger "$LEDGER" \
    --run "$parent" --seed "$seed" --out "$CHECKS/inputs-$letter.json"
  for policy in fixed varied
  do
    name="v2-context-$policy-$letter"
    python -BP -m mixture367.modal_reference --condition "$name" \
      --pool "$POOL" --start-from "$parent" --ledger "$LEDGER" \
      --typed-archive "$BUNDLE" --link-readonly-archive \
      --cumulative-limit-usd 250 > "$CHECKS/$name.json"
  done
done
python -BP - "$CHECKS" <<'PY'
import json
import sys
from pathlib import Path
from mixture367 import context_probe, modal_reference

if not __debug__:
    raise RuntimeError("context verification requires Python assertions")

folder = Path(sys.argv[1])
for letter in "ab":
    expected = json.loads((folder / f"inputs-{letter}.json").read_bytes())
    for name, row in expected.items():
        dry = json.loads((folder / f"{name}.json").read_bytes())
        context_probe.paired_dry_runs(folder, dry, modal_reference.spec)
        for key in ("seed", "query_sha256", "support_sha256", "schedule_sha256", "audit_sha256"):
            assert row[key] == dry[key]
        assert row["counts"] == dry["training_views"]
        print(name, row["audit_sha256"])
PY
```

The [pinned checks](../../../../scripts/mixture367/context_training.py)
bind the two model exports per seed and each of the four original
audits. The paid launcher requires this set of four dry runs from its
own revision. A resumed attempt must match the same initial audit after
removing the checkpoint link. An interrupted attempt still consumes
its full reservation.

The checkpoint logs give the cumulative time and peak allocated GPU
memory for each attempt, including validation through that checkpoint.
A controlled pause also saves `pause.json` after the checkpoint write.
For a complete run, sum the times for distinct attempts and take the
maximum peak. Count staging separately. If an uncontrolled interruption
loses the last interval, the saved measurements give lower bounds.
Keep this distinction when comparing the cost of the two conditions.


## First source upload

The first image build on revision `83fba593` stopped during entry into
`app.run`. The client reported that the temporary `source.tar` file had
changed. The provider reported a stopped app with zero tasks. The
launcher never reached the call site. There is no training measurement
from this attempt. The client checks file timestamps, and the original
temporary file is gone. We cannot identify what triggered that check.

For the read-only context upload the launcher now builds the source
before verifying the training bank. It checks the source identity,
permissions, digest and timestamp before reservation, before upload
and after upload. The provider's checks still apply.

The [reservation check](../../../../scripts/mixture367/reference_reservation.py)
pins the original submission, full traceback and provider status by
digest. The three private files live in a sibling `no-call-*` directory.
Only this exact first build can be excluded from the worker revision
comparison. Require exactly one immediate sibling submission for its
evidence key. A second such submission, inaccessible siblings, missing
or changed receipts or extra files in the refusal directory prevent the
exception. The original maximum charge remains in the ledger.
Starting the experiment still requires room for ten further
reservations. All training and continuations must use one revision.
There is no automatic resubmission.
