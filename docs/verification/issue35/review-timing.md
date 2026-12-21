# Can a trained checkpoint complete the full reviews?

This is a local engineering measurement. It was added after the A100
survey and the first two 15k training calls returned, before the
six-run architecture comparison or the first full trained-model
review. It does not change the [frozen decision](extension-plan.md).

Use the TabICL-like control with the first registered seed (36701)
at the fixed 15k endpoint. Keep its classification and regression
weights unchanged across all three reviews. No optimization, search
over models or use of the reporting panels is allowed. Only the time
and coverage of an actual review matter for this check.

## Procedure

1. Confirm the saved weights, true-label and shuffled-label outcomes
   on both CPU and accelerator, and the complete trajectory of the
   nine-dataset fast check. Stop if that trajectory blocks progress.
2. Transfer an immutable, fingerprinted CPU snapshot through the same
   [review process](../../../scripts/graph_supply/dev_worker.py) used
   by the paired trainer. Keep each cap in a separate process. Use
   three CPU threads on the local workstation and include model
   loading, checked file reads and scoring. Concurrent local work can
   increase these times.
3. At each cap score the same two held-out sets of 128 queries on
   each of the 48 authenticated development tables. Grow labeled
   contexts along the same prefix at each cap. Separate cases that
   actually reach the cap. Require all 288 splits to be present.
4. Save the aggregate receipt for each stage. Match all three to the
   control fingerprint in the published 15k comparison. Exclude these
   receipts from the ranking and any use for mixture selection.

Three reviews of a single endpoint do not demonstrate that a training
stage improved on its starting state. That requires an actual entry
and exit review on the *same* stage. No production stage advances on
this evidence. The [small untrained fixture](../graph-supply/monitoring.md)
remains a separate test of the implementation.

## What the three reviews cost

The [aggregate receipts](extended/review-timing.json) refer to the
same control weights at update 15,000 and the same two held-out
sets of 128 queries in each dataset. All 288 splits finished.
This is 36,864 predictions across three caps. They repeat 12,288
distinct query positions. The local process used three Torch
threads. The outer timer includes the snapshot, subprocess startup,
model loading, scoring, handoff and integrity checks.

| Scope | Labeled cap | At cap | Below cap | Inner seconds | End-to-end seconds | Minutes |
|---|---:|---:|---:|---:|---:|---:|
| A | 4,096 | 29 | 19 | 304.21 | 307.24 | 5.12 |
| B | 10,000 | 21 | 27 | 1592.73 | 1599.87 | 26.66 |
| C | 60,000 | 5 | 43 | 4819.48 | 4832.65 | 80.54 |

One pass through the three scopes took **112.33 minutes** on
this workstation. Only five datasets supplied 60,000 labels, four
binary and one multiclass. None of the 12 regression datasets
reached that limit. The receipt gives separate losses for the
full-length and shorter groups. Their compositions differ, so a
difference in loss between the two cannot be attributed to length.

The long review used an already returned checkpoint. Waiting for
a synchronous review like this on a paid accelerator could add
substantial cost. For a stage transition, finish and persist the
checkpoint, release expensive compute, run the review separately
and authorize the next stage only after receiving a valid decision.
No GPU was running for the 60k review. Concurrent load varied,
especially for the earlier reviews. The table measures one execution
of each scope. It cannot predict latency on another host, nor does
it establish a new accuracy ranking.

## Reproduce the timing measurement

Use the local environment and variables from the
[private replay](extension-replay.md). Start with an unused working
directory. `FINAL` below names only the control, seed 36701. For
another authenticated reproduction, use its actual final folder.
All data and evidence stay local. The script authenticates the
source bytes before opening the development tables.

```bash
export CUDA_VISIBLE_DEVICES=""
FINAL="$EXT/cloud/medium-muon-tabicl-36701-01"
for SCOPE in A B C; do
  python "$V/review_timing.py" measure --root "$EXT" --tables "$TABLES" \
    --folder "$FINAL" --scope "$SCOPE" --threads 3 --out "$TEMP/timed/$SCOPE"
done
python "$V/review_timing.py" bundle --runs "$TEMP/timed" \
  --release "$V/extended" --out "$TEMP/review-timing.json"
```

Threading, hardware and contention affect time. Compare the panel,
coverage, checkpoint identity, scope, task counts and split counts
first. Small differences from reduction order can affect aggregate
metrics. The three timed scopes use their own authenticated panels
and aggregate scores. They never enter the architecture report builder.
