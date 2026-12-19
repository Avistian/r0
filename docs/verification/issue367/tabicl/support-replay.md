# Reproduce the nested support and category diagnostics

The [length study](support-plan.md) and [category intervention](support-categories.md)
share one authenticated set of 24 high-cardinality tasks. Use the same
verified run directories as the [extra-pass experiment](context-training-results.md).
No command below trains a predictor. Only the last section reads local
development inputs.

## Score the same questions

Run from the repository root in the verified environment. Set `ROOT`
to the private `identity` directory, `VP` to the [isolated reference
interpreter](released.md) and `WORK` to an empty private output directory.
Keep the official checkpoints under `$ROOT/official`. Use the recorded
versions of NumPy and PyTorch. The scripts reject different weights,
questions and vocabularies.

```bash
set -euo pipefail
umask 077
doc=docs/verification/issue367/tabicl
export PYTHONPATH="$PWD/$doc:$PWD/scripts:$PWD/scripts/mixture367:$PWD/src"
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TRANSFORMERS_OFFLINE=1
models=(released v2-search-repeat-{a,b} v2-context-{fixed,varied}-{a,b})
curves=()
shuffles=()
for label in "${models[@]}"
do
  cpu=(python)
  if [[ $label == released ]]
  then
    cpu=("$VP" -s)
  fi
  for study in support_curve category_probe
  do
    dest="$WORK/$study-$label"
    "${cpu[@]}" -BPu "$doc/$study.py" --root "$ROOT" --label "$label" \
      --out "$dest.json" | tee "$dest.log"
    key=$(sha256sum "$dest.json" | cut -d' ' -f1)
    test "$(tail -n1 "$dest.log")" = "verified $key"
    if [[ $study == support_curve ]]
    then
      curves+=(--run "$label" "$dest.json" "$key")
    else
      shuffles+=(--run "$label" "$dest.json" "$key")
    fi
  done
done
```

The [length evaluator](support_curve.py) checks all 168 original
question sets and the two earlier released losses on each table. The
[intervention](category_probe.py) verifies the exact permutation and
checks the predictions on every untouched row. Weights stay frozen.
The reference uses the same r0 rank preprocessing for this diagnostic.
Its scores answer a different question from the upstream package's
results on the 48 development datasets.

## Rebuild the comparisons

```bash
catalog="$WORK/catalog"
python -BP "$doc/check_support_comparison.py"
python -BP "$doc/support_pack.py" --root "$ROOT" "${curves[@]}" --out "$catalog"
pin=$(sha256sum "$catalog/manifest.json" | cut -d' ' -f1)
python -BP "$doc/support_comparison.py" "$catalog" --digest "$pin"
python -BP "$doc/pooled_levels.py" "$catalog" --manifest "$pin" \
  --file "$catalog/levels.csv" "${shuffles[@]}"
```

Verify the printed digests before sharing results. To replay from
just a published catalog, use the same `support_comparison.py` command.
Use `--digest "$LEVELS"` in place of the run arguments to
`pooled_levels.py`, with the published SHA256 of `levels.csv`.
Both replays need only NumPy. The [loss tables](support_pack.py)
retain each seed separately. The [category analysis](pooled_levels.py)
joins capped losses by model, task and draw. The comparison averages
skills across seeds. It never averages the predictions.

## Count the input states

The [census](support_exposure.py) uses the regular training sampler
and the actual 32-level packer. Set `POOL` to the directory containing
the original corrected `ready` files. Set `TABLES` to the same local
development release used for the [original input census](vocabulary.md).
Use separate invocations and keep these development inputs offline.

```bash
for label in start v2-context-{fixed,varied}-{a,b}
do
  python -BPu "$doc/support_exposure.py" --runs "$ROOT/.." --pool "$POOL" \
    --label "$label" --out "$WORK/exposure-$label.csv"
done
python -BPu "$doc/support_exposure.py" --tables "$TABLES" \
  --label development --out "$WORK/exposure-development.csv"
```

The two 40,000-view training schedules have different orderings.
Check the multiset of source bytes, context lengths and query windows
before counting it once. Each 10,000-view extra pass chooses one
question stride per source. Count it separately per seed. For the
census, a minority occupies strictly less than 20% of a view's
labeled rows. The [graph sampling quota](scale-plan.md) instead
uses at most 612 of 3,072 labeled rows in the full table.
Counts are descriptive. A pooled cell can be an irrelevant predictor,
and a retained level can be hard to use.

The [observed input counts](level-coverage.md) compare these
populations again at matched row counts and locate the score gap
by vocabulary size.
