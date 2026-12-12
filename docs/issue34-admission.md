# Review a larger comparison before requesting compute

Use one immutable packet per #36 contrast. Start with
[the worked proposal](verification/issue34/packet.json) and
[its offline receipt](verification/issue34/receipt.json). The packet
fixes the question, candidates, code and environment, source and law,
role manifest, protocol digest, seeds, exposure in tasks, query targets
and shape counts, analysis, looks, thresholds, failure policy, limits
and stop rule. A change requires a new review. Baseline outputs are
descriptive only. Never feed them to a learner, filter or selector.

## Offline walkthrough

The fixture reserves seven cents per attempt across generation, rejects,
training, validation, storage and transfer. Two candidates require fourteen
cents under a sixteen-cent comparison ceiling. A third would need twenty-one.
These illustrative amounts have no spending authority. The digest below
pins the receipt bytes, which in turn pin the packet bytes.

```bash
claims=$(mktemp -d)
inspect_request() {
  python3 scripts/admission34.py docs/verification/issue34 \
    --pin 70a1954a397e056dba8952abebbaf5a64743a831a5206ab19743a25ab6d67bfc \
    --history "$claims" "$@"
}
inspect_request --candidate control --attempt 1
inspect_request --candidate control --attempt 1 --enabled
inspect_request --candidate control --attempt 1 --enabled
inspect_request --candidate extra --attempt 1 --enabled
inspect_request --candidate control --attempt 2 --enabled
inspect_request --candidate control --attempt 3 --enabled
cat "$claims"/*.json
```

Expect refusal with the switch off, one claim, duplicate refusal, the
second candidate claim, refusal without a confirmed infrastructure failure,
then retry exhaustion. Compare the claim hashes with sha256sum on the two
input files. The [retained decisions](verification/issue34/decisions.txt)
also show changed protocols, missing receipts and over-cap refusal. A new
retry receipt must pin the previous claim digest in failure.claim_sha256
and include a reference and FAILED_INFRASTRUCTURE status. No refund on
failure or missing billing. Any uncertain submission needs human
reconciliation before another request. Retain all attempts, input bytes
and decisions outside transient runner storage.

## Guarded lane and human handoff

ADR 0004 routes a reviewed agent:train request or manual dispatch through
the serialized factory caller. Never dispatch from a PR. The operator sets
actual dashboard and per-request caps and reviews the frozen protocol and
#37 evidence. A trusted reviewer checks each referenced receipt against
its source and the candidate, then pins the whole receipt outside the
candidate checkout. A hash protects identity. It cannot certify truth.

Before training, the factory must supply COMPUTE_ENABLED=true,
MAX_TRAIN_RUNS_PER_DAY, MAX_GPU, R0_RUN (candidate-attempt), R0_CANDIDATE,
R0_ATTEMPT, R0_ADMISSION (external directory holding both inputs),
R0_RECEIPT_SHA256 (trusted pin) and R0_RESERVATIONS (absolute persistent
directory for this packet, shared by every attempt, supporting file locks).
Use approval guarded and an execution object containing the exact run,
config_sha256, code HEAD, gpu, max_steps and max_wall_minutes. Never accept
these environment values from an issue body. A fixture-only receipt cannot
authorize this route. Keep one reservation store even across runner restarts.
The check takes an exclusive lock, verifies previous claims and reserves
before smoke. A failed smoke still leaves an unresolved claim.

The current reusable workflow does not provision these new inputs or a
persistent store. Admission stays closed until a reviewed factory change
binds the dispatch and its actual command to them. The real Modal training
entry point and benchmark data path also require separate delivery. The
offline tests exercise only the local admission boundary. They cannot
verify provider caps or enforce runtime shutdown. Before enabling the lane,
verify CPU smoke, dev eval, runtime stop enforcement and the provider limit.
Only the authorized execution step may see credentials. Retain a run
record, predictions and resource receipt for every candidate, including
failures. Reconcile estimates, reservations, measured usage and final
charges in the results PR. Merges and any protected protocol edits require
human review.

## Reconstruct one decision and its result after all four PRs

Run this in a checkout containing all four parts. The walkthrough uses
the public run record, ledger and tracking interfaces from parts 1–3.

```bash
review=$(mktemp -d)
python3 scripts/run_check.py python scripts/review_issue34.py "$review/control"
cd "$review/control"
cat results/leaderboard.csv results/budget-ledger.csv
sha256sum claims/control-1.json results/runs/control-1.json
cat spool/result-control-1/summary.json
```

Compare the two digests with [the retained reconstruction](verification/issue34/reconstruction.json).
The script simulates a new control attempt under the approved **fixture**
packet. It reuses the hand-worked prediction example with the proposal's
seven-cent reservation. The training exposure is simulated. The evaluation
has a single two-query task. Follow the claim embedded in the record back
to the receipt and packet. MAE and RMSE both equal 1 and settlement stays
UNKNOWN. The local summary exercises the export format without invoking an
SDK. No optimizer, real approval or paid request is involved.
