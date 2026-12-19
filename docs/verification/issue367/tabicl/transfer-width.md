# Do wide inputs and missing values explain the transfer gap?

**Most of the difference remains on ordinary complete tables.** The
10,000-step four-source control trails released TabICLv2 by .08924
on all 48 development datasets. It trails by .08979 on the 33 complete
datasets with at most 64 features. The two comparisons use the same
[saved predictions](window-results.md), including one prediction from
the official model on each task.

## Where the original difference occurs

[The new synthetic draw](graph-training.md) has at most 64 columns and
no missing values. Use those two properties to group the real
development datasets before examining performance of the new model.
Keep all 48 in the main development comparison. This breakdown does not
screen the data or determine the generator weights.

| Development inputs | Binary | Multiclass | Regression | Contribution to overall control minus released |
|---|---:|---:|---:|---:|
| Complete, up to 64 features | 16 | 6 | 11 | −.07100 |
| Complete, more than 64 features | 3 | 0 | 1 | −.00541 |
| Missing cells, up to 64 features | 8 | 0 | 0 | −.00917 |
| Missing cells, more than 64 features | 2 | 1 | 0 | −.00366 |
| All inputs | 29 | 7 | 12 | −.08924 |

Every contribution keeps the original per-dataset weight. Within a task
each dataset receives an equal share of one third. For example, each
binary dataset receives 1/87. The full difference is the sum of the
four rows, up to rounding. The first group accounts for 79.6% of the
gap. The two rows with missing data together contribute −.01283.
This decomposition locates the errors. It cannot say which features
caused them.

## Reweighting the complete subset

Now score the 33 complete datasets with at most 64 columns on their own.
Each task still contributes one third. The [paired analysis](transfer-width-base.json)
resamples datasets within task 10,000 times, keeping both training seeds
together. The intervals are conditional on these seeds.

| Single predictor per dataset | Mean skill | Difference from four-source control | Paired 95% interval |
|---|---:|---:|---:|
| Released TabICLv2 | .44606 | +.08979 | +.06255 to +.11979 |
| Four-source control | .35627 | Reference | |
| 45% Native | .35578 | −.00049 | −.00508 to +.00376 |
| History and Nine-wide | .34649 | −.00977 | −.02532 to +.00224 |

This exploratory slice gives no reason to reverse the
[development choice](source-results.md). The [missingness check](missing-flags.md)
tests whether exposing missing cells explicitly helps on the 11 affected
datasets. Even exact parity there would leave the majority of the gap.

## Reproduce the comparison

Use the verified schedules and query reports from the
[source study](source-results.md). The [script](coverage_transfer.py)
rechecks the underlying training exports and development identities
and rejects a panel with different group sizes. No new inference is
required.

```bash
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
doc=docs/verification/issue367/tabicl
python "$doc/coverage_transfer.py" --root "$OUT" --reference "$BASE/reference.json" \
  --scale paper --mixes 10000 native45 history-nine --out "$OUT/transfer-width-base.json"
```

After both new graph runs, use `--mixes 10000 typed` with a separate
destination. For the small model use `--scale cpu --mixes 10000 typed codes`.
