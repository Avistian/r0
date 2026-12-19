# Do source effects carry over to a smaller transformer?

This is a robustness check for the [two planned source comparisons](screen-plan.md).
The [paper-size experiment](window-results.md) remains the reference.
This check reuses the same physical data to ask about model size. It
cannot answer whether a ranking generalizes to a new generator draw.

## Design

Run the four-source control at 333,921 parameters total on CPU with the same
two seeds. The small v2 model has cell width 16, two heads, eight inducing
vectors, one column block, one row block and two in-context blocks. It retains
separate classification and regression networks and the full output heads.
As in the larger runs, each prediction uses a single task-specific transformer.

[The CPU runner](scale_cpu.py) reads the original plan for its condition
and rejects a different seed, training order or validation split. It
regenerates the schedule on a fresh start. Freeze the same 10,000 global
updates, batch size, learning-rate schedule, losses, context lengths,
held-out examples and optimizer. Use FP32 throughout on CPU. Bound the group
width at 96 columns and checkpoint activations above width 64. These changes
in arithmetic, grouping and device mean the results cannot isolate the
effect of parameter count alone.

Use synthetic validation, the independent 192-table mechanism panel and
the 48 development datasets separately. Compare the 5,000-step snapshot
and final step on the same queries. Count only the final step for the
source comparisons. Check the same three baseline criteria used for the
larger model before treating any source ranking as informative. A failure
at this scale is evidence about the cheaper learner. Report it even if
the paper-size comparison is positive. Repeat each promising source
contrast and report both seeds even if they disagree. Additional
comparisons at this size are exploratory.

## Local reproduction

Use the directories in [the main replay](replay-windows.md). Start with
`mix=10000`. For subsequent contrasts, `mix` is `native45` or `history-nine`.
The CPU runner uses only local synthetic data. Real data enters the
separate offline evaluator.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
mix=10000
for letter in a b
do
  tag="cpu-v2-$mix-$letter"
  original="$(dirname "$OUT")/paper-v2-$mix-$letter"
  if test -d "$original/interrupted"
  then
    original="$original/interrupted"
  fi
  run="$(dirname "$OUT")/$tag"
  python -u "$doc/scale_cpu.py" --mix "$mix" --letter "$letter" \
    --pool "$S1" --original "$original" --out "$run"
  python -u "$doc/cpu_study.py" --mix "$mix" --letter "$letter" \
    --root "$OUT" --pool "$S1" --out "$OUT/$tag-replay.json"
  python -m mixture367.tabicl_panel --run "$run" --out "$OUT/$tag-panel.json"
  for step in 5000 10000
  do
    label=$tag
    checkpoint=()
    if test "$step" = 5000
    then
      label="$tag-step-5000"
      checkpoint=(--step 5000)
    fi
    args=(--run "$run" --tables "$TABLES" --out "$OUT/$label-dev.json"
          --private-queries "$OUT/$label-private.json" "${checkpoint[@]}")
    python -m mixture367.tabicl_transfer "${args[@]}"
    python -m mixture367.tabicl_transfer "${args[@]}" --verify
  done
done
python "$doc/cpu_study.py" --mix "$mix" --root "$OUT" \
  --reference "$BASE/reference.json" --out "$OUT/cpu-v2-$mix-study.json"
```

If a local job has stopped and has a verified `checkpoint.pt`, repeat the
same training command with `--resume`. Do not mix output folders or resume
from the paper-size weights.

[The verification script](cpu_study.py) compares the optimizer history and
training counts with the main schedule audit. It replays the synthetic
monitor at initialization, step 5,000 and step 10,000 and links the saved
predictors to the same development queries. Keep the CPU parameter files,
GPU reservation records and private predictions outside version control.
