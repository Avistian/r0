# Reproduce the four-window training checks locally

These commands read existing synthetic run exports and local development
tables. They do not submit any training. The [screening plan](screen-plan.md)
specifies the contrasts and the [short-run procedure](from-scratch.md)
describes the controls and development split.

Use Bash from the repository root in the verified Python environment.
Set `OUT` to a private, fresh analysis folder beside the exported run
directories. First reproduce the short-run evidence there, including the
common initial weights, controls, `paper-learning-2500.json`, the verified
`paper-v2-2500-*-dev.json` files, their private query files and the
[official single-view reference](released.md). `S1` points to the four
immutable training pools, `TABLES` to the local development panel and
`BASE` to the directory containing `reference.json`. `LEDGER` is the
original local reservation ledger. Keep that ledger and the per-query
files outside version control.

## Check a training condition

Use `mix=10000` for the control. The same procedure works for
`native45` and `history-nine` when their complete exports are available.
It follows checkpoint links through interruptions. An interrupted attempt
can contribute a training history and a parent checkpoint, but cannot
stand in for a planned inference export.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
doc=docs/verification/issue367/tabicl
mix=10000
for letter in a b
do
  condition="v2-$mix-$letter"
  tag="paper-$condition"
  base="$(dirname "$OUT")"
  root="$base/$tag"
  baseline="$base/paper-v2-2500-$letter"
  while test -d "$baseline/interrupted"
  do
    baseline="$baseline/continuation"
  done
  run="$root"
  for step in 2500 5000 7500 10000
  do
    while test -d "$run/interrupted"
    do
      run="$run/continuation"
    done
    if test "$step" = 2500
    then
      python "$doc/check_windows.py" --pool "$S1" --run "$run" \
        --baseline "$baseline" --out "$OUT/$tag-windows.json"
    fi
    label="$tag"
    checkpoint=()
    if test "$step" != 10000
    then
      label="$tag-step-$step"
      checkpoint=(--step "$step")
    fi
    python "$doc/verify_capacity.py" --pool "$S1" --run "$run" \
      --condition "$condition" --out "$OUT/$label-capacity.json"
    args=(--run "$run" --tables "$TABLES" --out "$OUT/$label-dev.json"
          --private-queries "$OUT/$label-private.json" "${checkpoint[@]}")
    python -m mixture367.tabicl_transfer "${args[@]}"
    python -m mixture367.tabicl_transfer "${args[@]}" --verify
    python "$doc/scale_learning.py" --root "$OUT" --condition "$condition" \
      --ledger "$LEDGER" --stop "$step" --out "$OUT/$tag-learning-$step.json"
    if test "$step" = 10000
    then
      python -m mixture367.tabicl_panel --run "$run" --out "$OUT/$tag-panel.json"
    fi
    run="$run/continuation"
  done
done
```

[check_windows.py](check_windows.py) traces every physical row and target
through the four disjoint views. [verify_capacity.py](verify_capacity.py)
recomputes each export on 64 ordinary and 96 balanced synthetic validation
tables. [scale_learning.py](scale_learning.py) links the training log,
input schedule, manifest, CPU result, checkpoint parents and reservations.
It counts interrupted and rejected submissions at their full modeled
reservation. Only successful segments have complete measurement records.

## Pair results

Each call below uses the same original 48 development datasets and held-out
queries. Predictions on these queries contribute only to the local analysis.

```bash
errors="v2-$mix"
if test "$mix" = 10000
then
  errors=scale
fi
for step in 2500 5000 7500 10000
do
  report="$OUT/paper-v2-$mix-real-$step.json"
  python "$doc/scale_transfer.py" --root "$OUT" --reference "$BASE/reference.json" \
    --template "v2-$mix" --stop "$step" --out "$report"
  python "$doc/paper_errors.py" --root "$OUT" --tables "$TABLES" \
    --study "$report" --reference "$BASE/reference.json" \
    --out "$OUT/$errors-errors-$step.json"
done
```

After both control seeds, recompute the matched real and independent
synthetic checks with [screen_readiness.py](screen_readiness.py).

```bash
python "$doc/screen_readiness.py" --root "$OUT" --step 10000 \
  --reference "$BASE/reference.json" --out "$OUT/readiness-10000.json"
python "$doc/development_scores.py" --root "$OUT" --mixes 10000 \
  --reference "$BASE/reference.json" --out "$OUT/development-control.json"
cmp "$doc/development-control.json" "$OUT/development-control.json"
```

The [two planned comparisons](screen_mixtures.py) require all six completed
runs. They check the exact preplanned source and task counts, starting
weights and final inference identities before computing differences.

```bash
python "$doc/screen_mixtures.py" --root "$OUT" --reference "$BASE/reference.json" \
  --out "$OUT/screen-mixtures.json"
python "$doc/development_scores.py" --root "$OUT" --reference "$BASE/reference.json" \
  --mixes 10000 native45 history-nine --out "$OUT/development-mixtures.json"
for mix in native45 history-nine
do
  python "$doc/source_effect.py" --root "$OUT" --reference "$BASE/reference.json" \
    --scale paper --candidate "$mix" --out "$OUT/paper-$mix-effect.json"
done
```

Compare these four files with the [recorded results](source-results.md).
