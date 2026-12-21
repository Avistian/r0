# Replaying the 10k to 15k test

The [decision rule](extension-plan.md) and [monitoring protocol](monitoring-plan.md)
are separate. A failed safety check blocks an architecture choice.
The fast nine-dataset review never picks the model, mixture, hyperparameters
or endpoint. Keep D16 and #25 outside this procedure.

## Use the public evidence

Start in the checkout with the [repository environment](../../../README.md#verification-environments).
No accelerator or provider access is needed for an aggregate replay.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0
V=docs/verification/issue35
EV=docs/verification/issue367/tabicl
TEMP=$(mktemp -d)
python -m architecture35.report verify "$V/medium"
python -m architecture35.watch verify
python -IS "$EV/course/paired_changes.py" "$V/medium/errors-5000.csv" "$V/medium/errors-10000.csv"
```

The [review replay](../../../scripts/architecture35/watch.py) matches the
fingerprints of all six runs to their original 0, 5k and 10k scores.
It checks each panel, task count, aggregate and the two-increase stop
rule. Development metrics and data do not enter the accelerator archive.

The following checks the six sets of inputs to the decision. Relative checkpoints 0, 2,500 and 5,000 denote
cumulative updates 10,000, 12,500 and 15,000.

```bash
python -m architecture35.watch verify --endpoint "$V/extended"
python -m architecture35.report verify "$V/extended"
python -IS "$V/worker_clocks.py" "$V/extended"
python -m architecture35.endpoints "$V" --out "$TEMP/changes.json"
cmp "$TEMP/changes.json" "$V/extended/changes.json"
python "$EV/course/paired_changes.py" "$V/medium/errors-10000.csv" "$V/extended/errors-5000.csv" --intervals
```

The [timing calculation](worker_clocks.py) checks the training
time, memory, FLOPs and update count against the anonymous intervals.
It includes startup and dispatch tracing in the totals. Each
steady-state observation is one complete 100-update interval after
the first 100 updates. Variation also reflects different table widths.
See the separate [timing experiment](review-timing.md) for the cost of
transferring and reviewing a trained control locally.

The standalone classroom calculation reads the anonymous error tables. For
both layouts, compare `lead`, `seed_leads`, `ci95` and `ci9875`
against `vs_control` in the decision file. The last interval is the
family interval for this second look. It uses 10,000 resamples within
task with both training seeds kept together. Compare `gain` and
`change_in_lead` against the corresponding contrasts in `changes.json`.

To reconstruct a change by hand, take the published Brier error or
RMSE and compute (constant − error) / (constant + error). Subtract
the 10k Skill from the 15k Skill on the same dataset and seed. Take
the mean over seeds, then datasets within each task, then the three
tasks equally. To estimate a change in lead, subtract the control's
paired gain before averaging. A single-dataset omission removes both
seeds. Renormalize that task's mean and leave its one-third share
unchanged. This sensitivity check does not change the recorded decision.

## Rebuild the private synthetic inputs

Reproduction requires the retained #367 inventory and synthetic sources.
There are no automatic downloads. Follow the [parent replay](longer-replay.md)
to prepare the original training and monitor ranks. Use these directories.

| Variable | Input |
|---|---|
| `PARENT` | Original medium working directory with `prepared` and `cloud` |
| `POOL` | Original unpacked synthetic episodes, index and schedules |
| `ID` | #367 inventory root with typed and corrected archives, masks and measurement receipts |
| `HIST` | Prior synthetic search and protected panel records |
| `S1` | Stage-one receipts with generator source addresses |
| `UPSTREAM` | Already available, verified generator source tree |
| `EXT` | A fresh private directory for this continuation |
| `TABLES` | Authenticated 48-dataset development directory, local review only |
| `LEDGERS` | Operator's shared, locked reservation history |

For generation only, make the two evidence directories importable.
Use the same generator environment and checked upstream revision as
the [supplement study](../issue367/tabicl/scale-sampling.md). The
following loop is serial for readability. Independent indices can run
concurrently. Do not mix the files of different partitions.

```bash
(
  set -eu
  export PYTHONPATH="$PWD/$V:$PWD/$EV:$PYTHONPATH" HF_HUB_OFFLINE=1
  mkdir "$EXT"
  for i in {0..10}; do
    part="$EXT/binary-$i"
    python -s -BPu "$EV/scale_binary.py" --upstream "$UPSTREAM" \
      --part "$i" --parts 11 --out "$part"
    digest=$(sha256sum "$part/selection.jsonl" | cut -d" " -f1)
    python -BPu "$EV/scale_measure.py" --kind binary --input "$part" \
      --sha256 "$digest" --out "$part.jsonl"
  done
  python -s -BPu "$V/extension_cache.py" --identity "$ID" --folder "$EXT" \
    --historical "$HIST" --pool "$POOL" --s1 "$S1" --upstream "$UPSTREAM" \
    --parent "$PARENT/prepared" --regression "$ID/operations/improve" --workers 6
)
python -m architecture35.stage --cache "$EXT/prepared" --receipt "$EXT/staged.json" --extend
```

The [selection code](extension_draw.py) verifies 3,008 request slots,
all refusals and the measurements of every accepted proposal. Each
slot can end without a candidate after 128 attempts. Check the
[regression archive receipts](extension-regression.json) and rebuild
missing original payloads only at their original digests. The same
selection rule runs twice independently for a full replacement.
The [cache builder](extension_cache.py) checks the source inventory,
consumed row sets and class schedules. It rejects duplicate tables
or overlap with prior training and both synthetic panels. It also
counts queries matching a labeled feature vector inside the table.
A repeated row within one problem does not make two problems equal.

## Check the archive choice and the sampling history

The [historical check](extension_history.py) compares the original
10k source index with the alternate archive using three different
keys. Checking only delivered payloads misses changes to a problem
that keep its source fixed. It also checks the attempts in the
earlier interrupted supplement, including refusals. An incomplete
request at the end of a partition receives credit only for the
recorded prefix, never for a completed problem.

In the new draw we separately replayed the remaining requests at
four fixed partition offsets with six free CPU workers. Each replay
starts at attempt zero using the same sampler. Keep all 83
replays outside the inventory. For a fresh serial reproduction use
the same offline environment as above and a new directory.

```bash
PYTHONPATH="$PWD/$V:$PWD/$EV:$PYTHONPATH" HF_HUB_OFFLINE=1 \
  python -s -BPu "$V/extension_history.py" --identity "$ID" --folder "$EXT" \
    --regenerate-from "$UPSTREAM" --rerun "$TEMP/replication" --out "$TEMP/history.json"
cmp "$TEMP/history.json" "$V/extended/history.json"
```

Omit `--regenerate-from` and point `--rerun` at retained replication
files for an audit without regeneration. Match every recorded
attempt, including its position and final reason, against the
original 11 partitions. For acceptances check the second payload
against the digest in the matching line.

The [aggregate check](../../../scripts/architecture35/draw.py) used
by the public replay binds `draw.json` and `draw-receipts.json` to
one digest. It checks the original quotas, counts of physical
sources and disjoint windows, refusal accounting, probe seal,
training manifest and both order digests. Only the private replay
can inspect actual rows.

## Inspect the authorized experiment without submitting work

The following commands omit upload and submission. A dry plan requires
the original matching ledger at the point being audited. Reservations
are cumulative. Do not reset the history to make an earlier plan fit.
For a completed trial, inspect the saved receipt and report instead.

```bash
SURVEY="$EXT/cloud/surveyNext01"
python -m architecture35.launch --profile medium --extend --ledgers "$LEDGERS" \
  --cache "$EXT/prepared" --out "$SURVEY"
# After an authorized operator supplies survey results
python -m architecture35.audit "$SURVEY"
```

Only accept a common horizon of 5,000 steps. The survey performs the
original checks and times the extra synthetic validation. Additional
25k and 60k width-512 checks have no vote in this comparison. Each
uses fresh disposable weights, one warmup, one timed optimizer update
and one timed inference after warmup. Keep skipped and OOM outcomes
visible. These are shape measurements without a live feeder.

For each of `tabicl`, `axial` and `latent-row`, set `ARM` and both values
of `SEED` in turn, 36701 and 36702. Use the exact 10k state of that
cell. Its cosine cycle was complete. Start a new FP32 Muon optimizer
and a 50-update warmup to 0.0001. Subsequent resumes must carry the
optimizer, cursor, complete synthetic review history and RNG. The worker
keeps the most recent three full recovery states within each segment and
also exports opening and midpoint weights. Keep the 5k, 10k and 15k
review states separately so the best reviewed checkpoint is never
discarded. A deployment might choose it for recovery. The architecture
test always scores the fixed endpoint.

```bash
KEY="medium-muon-$ARM-$SEED"
FIRST="$EXT/cloud/$KEY-01"
python -m architecture35.launch --profile medium --extend --ledgers "$LEDGERS" \
  --cache "$EXT/prepared" --survey "$SURVEY" --steps 5000 \
  --arm "$ARM" --seed "$SEED" --parent "$PARENT/cloud/$KEY-02" --out "$FIRST"
```

For an interrupted continuation replace `--parent` with
`--start STEP --resume PREVIOUS_FOLDER` and use a new output directory.
Use only the last authenticated durable step. A parent checkpoint
and a continuation resume are mutually exclusive. The [cost guard](../../../scripts/architecture35/budget.py)
counts each submission even if it fails. It binds the funding calculation
to the latest survey under the ledger lock and refuses a different
survey after any run starts. Only a clean time limit with a verified
checkpoint permits resumption. Training exceptions and failed safety
checks invalidate the segment even if it had previously saved weights.

## Recheck the six returned models locally

For each cell set `FIRST`, `MID` and `FINAL` to the folders containing
the initial state, 2,500-step checkpoint and final state. A single
segment can contain all three. Three clients stopped during setup
before any remote training call. Their reservations remain in
`attempts.csv` even though they wrote no checkpoint or result.
For `axial-36701` and both `latent-row` seeds the first returned
segment is `-02`. For the others it is `-01`. Use the segments with
returned results for the recovery check. Preserve all submissions
for the separate accounting check.

No private query files enter the public release. The second pass
checks the raw predictions against the original targets without
predicting again.

```bash
export CUDA_VISIBLE_DEVICES=""
mkdir -p "$EXT/recoveries"
segments=()
for d in "$EXT/cloud/$KEY-"*; do
  if [ -f "$d/result.json" ]; then segments+=("$d"); fi
done
python "$V/continuation_recovery.py" --out "$EXT/recoveries/$KEY.csv" "${segments[@]}"
python -m architecture35.confirm --folder "$FINAL" --cache "$EXT/prepared" \
  --out "$EXT/confirm/$KEY.json"
python -m architecture35.watch measure --folder "$FINAL" --tables "$TABLES" \
  --out "$EXT/validation/fast" --arm "$ARM" --seed "$SEED" --step 15000
for step in 0 2500 5000; do
  case "$step" in
    0) folder=$FIRST ;;
    2500) folder=$MID ;;
    5000) folder=$FINAL ;;
  esac
  for mode in "" "--replay"; do
    python -m architecture35.evaluate --profile medium --extend --steps 5000 \
      --method muon --step "$step" --folder "$folder" --arm "$ARM" --seed "$SEED" \
      --tables "$TABLES" --out "$EXT/eval/$KEY-$step" $mode
  done
done
```

To reproduce a fast check from the earlier run, pass step 0, 5000 or
10000 to `watch measure` with the corresponding parent segment and
a fresh output directory.
Allow for different timing. The public preflight seal covers the
recorded receipts, including their original durations.

After all six runs finish, rebuild in a fresh directory. The report
checks the 15k fast review and the 10k opening evidence before ranking.
A failed analysis or replay leaves no published decision. The private
[continuity check](../../../scripts/architecture35/continuity.py)
re-encodes each opening prediction file using its original model metadata.
Every value, logit, class order, interval, query ID and panel split
must reproduce its original SHA-256. The public check compares the
recorded digests with both lists of identities and the errors byte for
byte. The public part cannot establish which private inputs ran.

```bash
RELEASE="$EXT/released"
python -m architecture35.report build --root "$EXT" --survey "$SURVEY" \
  --ledgers "$LEDGERS" --tables "$TABLES" --out "$RELEASE"
python "$V/worker_clocks.py" "$RELEASE" --root "$EXT"
python -m architecture35.costs --root "$EXT" --ledgers "$LEDGERS" \
  --profile medium --extend --out "$EXT/rebuilt-costs"
python "$V/isolation.py" --root "$EXT" --release "$RELEASE" \
  --out "$RELEASE/isolation.csv"
python "$V/unseen.py" --root "$EXT" --release "$RELEASE" --workers 6 \
  --out "$RELEASE/unseen.json"
python "$V/unseen_dev.py" --eval "$EXT/eval" --tables "$TABLES" \
  --release "$RELEASE" --out "$RELEASE/unseen-dev.json"
python "$V/thresholds.py" --eval "$EXT/eval" --tables "$TABLES" \
  --release "$RELEASE" --out "$RELEASE/thresholds.csv"
```

The worker-time estimate uses elapsed seconds and the reserved
configuration. The posted amounts come from a separately authorized
billing read restricted to the run IDs and temporary input volume.
Current-hour usage can be missing. Neither one is a settled invoice.
