# #367 · Offline screening and tie decisions

[decide.py](../../../scripts/mixture367/decide.py) reads local JSON and
writes a fresh report. It never submits jobs. Every result includes
`launch_authorized=false`. Piotr owns all paid execution and approval.
The calculation checks file integrity and operator records. It cannot
authenticate an approval, validate provider billing or verify a live run.

## Replay a complete synthetic example

From the repository root in the existing development environment, build
a packet using the [fixture builder](../../../tests/comparison/test_decision.py).
The example creates simulated scores and costs, without reading tables.
The fixture uses the locked proposal counts and training seeds.

```bash
export PYTHONPATH="$PWD/src"
work=$(mktemp -d)
python - "$work" <<'PY'
import json, runpy, sys
from pathlib import Path
root = Path(sys.argv[1])
fixtures = runpy.run_path("tests/comparison/test_decision.py")
packet = fixtures["screen"](root)
packet["S1"]["history"] = fixtures["run_record"](root, "history", (0.48, 0.54, 0.54))
(root / "packet.json").write_text(json.dumps(packet, indent=2))
PY
python scripts/mixture367/decide.py "$work/packet.json" --out "$work/result.json"
```

With this fixture native has Skill 0.50 and History has 0.52. Its
binary delta is exactly −0.02, so it remains eligible. The example
returns `SELECTED S1_LEAD` for History. This is a mechanics test only.

## Build the packet in three phases

Use local files under the packet directory. All paths are relative to
it. Each `receipt` or `evaluation` path has a sibling field with
`_sha256` appended to the key, containing the lowercase SHA-256 of
the original file bytes.

1. **Price before screening.** Supply `probe` with `receipt` and
   `receipt_sha256`, plus `draws` mapping each arm to its frozen
   prep draws per inventory. Use `native` 1,200, `history` 2,400,
   `revised-split` 1,200, `nine-wide` 1,200 and `equal-weight` 1,152.
   Preserve every proposal and refusal in the preparation ledger.
   Stop on shortages. Never retry into a complete panel or substitute
   another family. The probe receipt records
   `status="MEASURED"`, `updates=200`, `batch_datasets=4`,
   `rows=4096`, `context_rows=3072`, `max_features=512`, elapsed
   `seconds`, total `observed_usd`, whole-host `usd_per_hour`,
   `rate_source` and `extra_usd_per_run` for costs outside the timed
   updates. Use the same qualified small learner and host for all
   arms. Price each 10,000-table run by scaling elapsed time from
   800 tables, then adding extras. The five runs plus the observed
   probe must fit $65. Below 3 tables/s, HOLD for repricing. A shorter
   test cannot decide the 2,500-update comparison. A `PRICED` result
   still needs operator review.
2. **Screen.** Use training seed 36701 for every arm. Add `S1` with exactly those five arm keys. Each entry
   contains `evaluation`, `evaluation_sha256`, `receipt` and
   `receipt_sha256`. Use the Step 0d CLI output for the final
   checkpoint. Each cost receipt supplies `status="MEASURED"`, `arm`,
   the matching `run_id` and total `observed_usd`. Include all costs,
   including retries, in the amount attributed to each run. Reconcile
   against the #34 ledger separately. The observed total including
   the probe is subject to the same $65 ceiling. Retain all other
   checkpoint evaluations separately.
3. **Break ties.** When the report lists `s2_required`, preserve
   the screening packet. Only after Piotr's separate approval, add
   `s2_approval` containing `by="Piotr"`, a `reference` to the actual
   approval, the report's `screen_sha256` and approved `ceiling_usd`
   for the additional runs. Recheck the estimate before execution.
   Add `S2` in the same format as `S1` for exactly the requested arms,
   with training seed 36702 for all of them. The seed reservation grants
   no spending authority. Both estimated and observed
   S2 cost must fit that separate approval. The approval reference is
   recorded by the operator and bound to the screening packet hash.

## What decides

The script checks the 48 pinned dataset IDs, task and row counts,
paired source and split hashes, target, missingness, baselines, learner,
training seed, schedule and 10,240,000 consumed query targets per run.
It recomputes Skill from losses and verifies the reported means.
A nonpositive baseline gap must be flagged and excluded consistently.
Each of binary, multiclass and regression must contribute scored rows.
The three means receive equal weight. Missing or inconsistent evidence
produces `INVALID` and exit code 2.

Only S1 arms at least +0.01 above native with no task delta below
−0.02 are eligible. With no eligible arm, HOLD and retain native.
For a tie, include every arm within 0.01 of the best S1 result, even
native. Eligibility remains fixed at S1. Compare two-seed means,
then favor fewer draws among eligible arms within 0.01 of the highest
mean. Equal minimum draws produce HOLD between the tied arms. If a
leader fails eligibility and no eligible arm lies in the top band,
the script returns HOLD for human review. A selection here addresses
the pilot only. The wider #36 transfer checks remain separate.

## Scope of the existing evidence

As reviewed on main at `02a18c80`, the closed prerequisite tickets
establish different kinds of evidence.

- The [#25 candidate specification](../../../docs/specs/0025-evaluation-protocol.md)
  still records revised protocol acceptance and dataset admission as
  pending. The #367 development panel does not consume any #25 milestone
  data or change that state.
- The [#26 comparison specification](../../../docs/specs/0026-offline-comparison.md)
  records Piotr's approval of the offline scope. The [implementation
  record](https://github.com/Avistian/r0/pull/68) leaves real TabPFN
  compatibility and feasibility unverified. Keep TabPFN descriptive.
- [#32 v2](../issue32-v2/README.md) records the learning and recovery
  protocol. The [checkpoint-order fix](https://github.com/Avistian/r0/pull/356)
  addresses clock rollback. Neither measures the five new 4,096-row arms.
- The [#34 receipt](../issue34/receipt.json) explicitly says
  `fixture-only`. The [gate exercise](../issue34/decisions.txt) tests
  rejection and durable claims. Neither establishes live authorization,
  actual provider charges or the availability of the operator's kill switch.
- [#366 handoff](../issue366/handoff.md) preserves the paired CPU findings
  and unresolved coverage and cost gaps. Its 1,024-row candidate results
  cannot establish transfer at 4,096 rows. Retain the exploratory
  open-data leaders separately from the five screening arms.

A mechanical selection here is specific to the TabArena development
panel. Family substitution, held-out mechanism and independent challenge
evidence from #36 remain separate requirements for a #35 handoff.
