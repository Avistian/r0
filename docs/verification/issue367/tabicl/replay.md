# Reproduce the transformer checks

Run from the repository root in an existing project environment. Use the
four original S1 publications matching the [pins](../assembly/supply/pins.json).
Keep outputs private. Documents in this folder contain aggregates and
hashes. The prepared arrays, development data and checkpoints stay local.

## Synthetic training

Set `S1` to the directory containing the four arm directories. Each has
a `pool/published.json`. Set `OUT` to a new directory. No real data path
is used below. Local replay of all runs can take hours.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DOC=docs/verification/issue367/tabicl
mkdir "$OUT"
python "$DOC/check_inputs.py" --pool "$S1" --out "$OUT/quality.json"

train_reference() {
  local name=$1 steps=$2 seed=$3 version=$4
  shift 4
  python -m mixture367.tabicl_train --pool "$S1" --out "$OUT/$name" \
    --mixture native,history,nine-wide,equal-weight --profile small --init labels \
    --steps "$steps" --seed "$seed" --batch 4 --queries 32 --context 96 \
    --interval 128 --lr 0.0005 --validation 64 --schedule-version "$version" "$@"
}
for letter in a b; do
  seed=36701
  if [ "$letter" = b ]; then seed=36702; fi
  parent="$OUT/prefix-$letter"
  train_reference "prefix-$letter" 768 "$seed" 2
  train_reference "short-$letter" 896 "$seed" 2 --extend-from "$parent"
  train_reference "long-$letter" 896 "$seed" 2 --extend-from "$parent" --context-stage 768 512
  train_reference "base-$letter" 1536 "$seed" 2 --extend-from "$parent"
  train_reference "screen-$letter" 896 "$seed" 3 --context-stage 768 512
  train_reference "nominal-$letter" 896 "$seed" 3 --context-stage 768 512 --observation nominal-v1
  for key in prefix short long base screen nominal; do
    name="$key-$letter"
    python -m mixture367.tabicl_transfer --run "$OUT/$name" --pool "$S1" \
      --skip-extra 704 --count 384 --long 512 --out "$OUT/$name-synthetic.json"
    python "$DOC/check_rules.py" --run "$OUT/$name" --out "$OUT/$name-rules.json"
  done
  for key in long screen nominal; do
    name="$key-$letter"
    python "$DOC/lookup.py" --run "$OUT/$name" --out "$OUT/$name-lookup.json"
  done
  python "$DOC/effect_control.py" --run "$parent" --pool "$S1" --out "$OUT/effect-$letter.json"
done
python "$DOC/rule_control.py" --run "$OUT/prefix-a" --pool "$S1" --out "$OUT/rule-control.json"
python -m mixture367.tabicl_reference --pool "$S1" --runs "$OUT" --out "$OUT/paired-inputs.json"
python "$DOC/category_slices.py" --runs "$OUT" --pool "$S1"
python -m mixture367.tabicl_reference --pool "$S1" --inspect-views --out "$OUT/standalone.json"
```

The actual CPU prefix A reused the earlier identical
[768-step v2 checkpoint](replication.md). The context verifier checks the
on-disk parent digests within a replay. Serialized checkpoint byte hashes
can differ across machines. The paired schedules and weights can also be
checked separately.

The last command checks the source inventory and all 28,672 scheduled
views across four standalone arms and two seeds. The resulting
[plans](standalone.json) include exact training commands with S1 and
RUN as placeholders for the source directory and a fresh output directory.
This is a dry run. The two seeds share the same publications. The second
seed here changes initialization and order, and does not constitute a
separate S2 publication. Starting weights are generated from scratch.
Each plan lists its training order hash and the common validation and
reserved split hashes. To plan the observation variant as the primary
input policy, add `--observation nominal-v1` and use a new output file.

## Local development inference

Set `TABLES` to the existing #367 TabArena development directory and
`PREVIOUS` to the retained native step-2500 evaluation for the frozen tree
controls. Training is already finished. None of these commands accept a
training optimizer or produce a checkpoint. Do not run with assertions
disabled.

```bash
python "$DOC/check_inputs.py" --tables "$TABLES" --out "$OUT/dev-inputs.json"
for letter in a b; do
  for key in prefix short long base screen nominal; do
    name="$key-$letter"
    python -m mixture367.tabicl_transfer --run "$OUT/$name" --tables "$TABLES" \
      --out "$OUT/$name-dev.json"
  done
done
python "$DOC/check_reference.py" --tables "$TABLES" --previous "$PREVIOUS" \
  --out "$OUT/reference.json"
python "$DOC/context_study.py" --runs "$OUT" --pool "$S1" --out "$OUT/context-study.json"
python "$DOC/observation_study.py" --runs "$OUT"
```

The development inference call scores the raw inputs on all 48 datasets.
The control check reproduces simple and tree losses on the 42 accepted by
the original recipes. For six previously refused datasets it uses a
separate diagnostic tree variant. On each oversized feature, keep the 254
most frequent context levels with lexical tie breaking and pool the rest.
Missing and previously unseen values retain separate indicators. This
changes only the tree. The original comparison stays incomplete.

## Bounded GPU capacity check

The default configuration has 200 updates. The launcher also accepts
named, fixed training schedules. Its default action is local validation
and a quote. For a fresh schedule it reads all training and validation
payloads before any lease. It never mounts a real panel. It uses
the [same reservation logic](../../../../scripts/mixture367/modal_probe.py)
and [evidence transport](../../../../scripts/mixture367/probe_provider.py)
as the older wrapper. The output of this check cannot pass the original
learner's decision gate.

```bash
python -m mixture367.modal_reference --pool "$S1"
```

For an approved submission only, the additional arguments are
`--execute-paid-run --ledger "$LEDGER" --spent-usd "$SPENT" --out "$GPU_OUT"`.
LEDGER must point to the existing shared reservation history, including
unsuccessful calls. SPENT is observed cumulative spend. GPU_OUT must be
fresh. The launcher checks `I_APPROVED_PAID_RUN=yes`. By default it
requires the scoped service identity. Use `--personal-workspace` with
the matching personal workspace name only with explicit operator
authorization for that account. The older wrapper continues to require
the service identity. Never put credentials in the command or repository.

One A100 worker can use four physical cores and 16 GiB of host memory.
The worker uses a 1,800 second alarm, a 2,100 second function limit and
no automatic retries. The estimate includes startup and cooldown.
The initial workspace default builder failed before any function call.
The successful submission used image builder 2025.06. The launcher now
sets this for the submission only. It never changes the account profile.

After download the following command checks the actual evidence against
the source publications and evaluates the recovered weights on the same
64 synthetic validation tables using a CPU. The absolute and relative
tolerances are both 0.0001 for the task means.

```bash
python "$DOC/verify_capacity.py" --run "$GPU_OUT" --pool "$S1" --out "$OUT/capacity.json"
```

## Recover a client disconnect during a segmented run

The [provider](../../../../scripts/mixture367/probe_provider.py) detaches
new segmented transformer runs from the client. A client disconnect may
leave the **same paid call running** until its scheduled stop or timeout.
Each submission still has one worker, zero retries and the original
deadline. Every segment requires its own reservation. The original pilot
and single-segment configurations keep their existing lifecycle.

If the directory already contains `submission.json`, `app.json` and
`call.json`, retrieve the result of that call first. Use the same
authorized account as the original submission. Set `GPU_OUT` to that
segment's directory and `LEDGER` to its original ledger. With an approved
personal account also pass `--personal-workspace` with that workspace.

```bash
python -m mixture367.collect_reference --run "$GPU_OUT" --ledger "$LEDGER"
```

The [collector](../../../../scripts/mixture367/collect_reference.py)
checks the reservation, client records and returned file list. It polls
the [existing call](https://modal.com/docs/sdk/py/latest/FunctionCall#from_id)
and fetches only missing evidence. It checks every saved file against the
returned digests. It never submits work or changes the ledger. An
interrupted checkpoint stays under `interrupted/`. Use the separate
`--continue-from` path only after verifying the checkpoint and charging
a fresh reservation. A missing call ID or a client timeout does not
establish that training stopped. Inspect the existing app first.

## Balanced evaluation

Set GPU_OUT to the recovered run above. The four matched CPU runs use the
same total exposure. Report the shorter GPU probe as a capacity diagnostic
on its own. Evaluation needs no accelerator.

```bash
python -m mixture367.tabicl_transfer --run "$GPU_OUT" --tables "$TABLES" --out "$OUT/gpu-dev.json"
python "$DOC/lookup.py" --run "$GPU_OUT" --out "$OUT/gpu-lookup.json"
for name in screen-a screen-b nominal-a nominal-b gpu; do
  run="$OUT/$name"
  if [ "$name" = gpu ]; then run="$GPU_OUT"; fi
  python -m mixture367.tabicl_panel --run "$run" --out "$OUT/$name-panel.json"
done
python "$DOC/panel_study.py" --runs "$OUT"
python "$DOC/category_slices.py" --runs "$OUT" --tables "$TABLES" --gpu "$GPU_OUT"
python "$DOC/lookup_controls.py" --runs "$OUT" --gpu "$GPU_OUT"
```

[The panel](../../../../scripts/mixture367/tabicl_panel.py) runs on any
completed shared mixture checkpoint. The aggregate study expects the five
runs above, the verified capacity receipt and the matching development
and baseline reports. The latter use a separate invocation of the model.
The two panels never feed training. Each per-run JSON stores ordered
synthetic identities, all errors and cell summaries. Only aggregated
results go into this review.
