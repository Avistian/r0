# Do the actual training inputs cover the reference tasks?

The [earlier paired experiment](../../issue366/search/strata/paired-results/README.md)
measured 32 synthetic references in 16 inventories. It found that
Nine-wide and the revised split cleared the synthetic coverage floors
on all 32. The [training comparison](source-results.md) instead used
the equal four-source blend and two alternatives. Each draw uses a
different set of accepted tasks. Measure coverage again on the inputs
that reach the learner. A generator score cannot pick a trained model.

## Reproducing the original Native results

The [replay](walkthrough_reference.py) checks 64 local ledgers against
their original per-panel receipts and a single digest of the ordered
file hashes. It found 76,800 distinct raw source hashes. Each reference
contains 1,200 anchor and 1,200 baseline proposals.

The [verification record](walk-reference.json) reproduces **480 of
480 measurements** in the [original Native report](../../issue366/search/strata/paired-results/native-panels.csv).
On each panel those are coverage, the lower tenth percentile over 20
draws, the fraction outside the reference that was learnable, and
predictive behavior, separately for classification and regression,
plus seven catalogue counts. This check excludes the old local real
table hit counts. Keep those separate from the current development set.

| Native measurement | Classification | Regression |
|---|---:|---:|
| Average primary coverage | .87580 | .88120 |
| Worst primary coverage | .84333 | .83828 |
| Worst lower tenth percentile | .83714 | .82805 |
| Reference floor | .85 | .80 |

Native cleared both primary and lower-decile floors on **29 of 32**
panels. A catalogue hit requires at least five accepted tasks sharing
a refined width band and missing-value band or, for TabArena, number of
classes. The [catalogues](../../issue366/search/strata/paired-results/catalog/README.md)
have 762 memberships with overlap. Native covers 29 of 38 TabArena
classification entries and 11 of 13 regression entries on average.

## Comparable observations from the training publications

Use the [same four fixed diagnostic models](../../../../scripts/mixture366/measure.py)
and feature statistics as in the paired experiment. The
[input audit](walkthrough_inputs.py) checks every selected table's
file hash. For each distinct synthetic source address, sample 1,024
rows without replacement from its 3,072 labeled rows. Seed NumPy with
36776 and the first 64 bits of the source digest. Shared sources use
the same rows across conditions. Fit the diagnostics on 614 and score
the other 410. No training query or real example enters this step.

Decode synthetic category strings to the original integer levels.
Use the diagnostic models' context-only scaler. Record declared or
effective class count as in the training adapter and count explicit
categorical columns independently of the eight feature statistics.
The older statistic called categorical counts features with at most
ten values. It includes discrete numbers and excludes higher-cardinality
categories.

Retain the original boosted-tree thresholds for error reduction against
a constant. Below .02 is weak, above .98 is near-perfect, and a
regression below .15 is hard. These thresholds apply to reduction in
classification error or squared regression error. The development
[model skill](window-results.md) uses a different metric.

The 32 panels are historical checks. Coverage of the accepted tasks
does not reconstruct the generation cost, refusal rate, supply speed
or production decision. Comparing different subsets of the same
synthetic source population also cannot confirm a final mixture.

## Reproduce locally

Keep the existing paired banks read-only. Use the same offline
[training pool and inventory](task-mix.md). Include the earlier
measurement scripts in the import path. Use fresh output files.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/scripts/mixture366:$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
doc=docs/verification/issue367/tabicl
python "$doc/walkthrough_reference.py" --bank "$SOURCE366" \
  --out "$OUT/walk-reference.json"
for arm in native history nine-wide equal-weight fresh
do
  python "$doc/walkthrough_inputs.py" --root "$OUT" --pool "$S1" \
    --arm "$arm" --out "$OUT/walk-input-$arm-0.jsonl"
done
```

`SOURCE366` is the parent of the original `bank48` through `bank63`
folders. The `fresh` input requires the separate verified
[publication](graph-training.md). A partial audit may resume at a
complete record boundary with `--resume` and the same inputs and code.
Keep individual per-table scores locally.
