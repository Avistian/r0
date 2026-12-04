# Fixed corpus sample: context learning curves

This diagnostic applies the public `generation.probe_learning_curve` API to a
uniform sample of 100 of the existing 1,000 finite readiness problems. It does
not regenerate favorable problems, filter tasks, or train a foundation model.
The original corpus is authored r0 coverage, not verified paper equivalence.

```text
1,000 saved tasks -> freeze 100 IDs and archive hashes (seed 202)
                 -> 3 repeated context holdouts, fits at 8 / 32 / 128 rows
                 -> paired gains, learner gaps, explicit class coverage
```

Run against a supplied readiness request (the request locates existing archives):

```sh
python3 scripts/run_check.py python scripts/inspect_corpus_learning_curves.py \
  /tmp/issue29-readiness-report-v2/request.json /tmp/curves-fresh
```

The output must be fresh. Selection is `random.Random(202).sample` of tasks sorted
by ID, without replacement. `selection.json`, including every selected archive
SHA256, is written before the first probe fit. The request SHA256, corpus source
commit, generator driver hashes, runner hash and public probe implementation hash
are bound in provenance. Source/archive hashes must match to compare replay.
The raw reports also record NumPy and scikit-learn versions; exact replay is scoped
to those versions. Archive metadata is checked against task type, feature count, seed and task ID.
Unexpected failures retain the failed ID, completed IDs and pending selection.

The protocol uses 192 context rows, 64 held-out context rows, three repeats and
32-tree, depth-six forests. The separate 64 query rows are not used. Within each
repeat, all sizes share the same held-out rows and training sets are nested;
the runner checks both facts before subtracting losses. Repeats may overlap and
are not independent datasets or confidence intervals. Small probe fits occur,
but foundation-model training consumption is zero.

## Retained measurements

The committed [packet](research/corpus-learning-curves/summary.json) retains all
100 selected records, per-task mean paired gains for 8→32, 32→128 and 8→128, mean capacity
gaps at each size, available/requested repeat counts, class-gap counts,
unavailable-fold counts, and report hashes.
Compact CSV tables are partitioned only to meet the repository's per-file size guard.
`reports/<task-id>.json` in the raw output preserves each complete public report:
indices, predictions, targets, losses and transformations. These larger files
and the per-repeat paired records remain local and can be exported together;
the runner reproduces them from the
bound source corpus. Committed SHA bindings are not a substitute for inspecting
raw predictions when reviewing individual cases.

Positive gain means lower loss at the larger context size. A positive capacity
gap is **linear loss minus forest loss**, so it favors the forest. Regression
uses the API's bounded squared-error proxy, not R² or MSE. Classification uses
error; balanced-error gains average only holdout-present classes. Absent-class
performance remains unmeasured rather than being filled with zero.

Groups preserve task type and report separate marginal family, feature count,
tree-only depth, network-only hidden-width and noise-regime slices. They are not balanced samples or
joint causal comparisons; shape and noise may be confounded. Groups retain unique selected task IDs/counts and available/requested repeat
pairs. The latter are not independent tasks. Per-task tables preserve missing-outcome counts; the full raw records preserve
reasons, class identities and every repeat value. Different
metrics and task types must not be pooled.

All 100 sampled tasks produced all nine requested folds (900 available). Of 594
classification folds, three lacked a holdout class and five had single-class
fits; all remain in the reports. The sample contains 32 binary, 34 multiclass and
34 regression tasks. The following descriptive means each use three paired
repeats per selected task:

| Task type | Paired observations | Linear gain 8→128 | Forest gain 8→128 | Linear−forest at 128 |
| --- | ---: | ---: | ---: | ---: |
| Binary | 96 | 0.058105 | 0.054525 | 0.002441 |
| Multiclass | 102 | 0.071385 | 0.077665 | -0.003370 |
| Regression | 102 | 0.094474 | 0.117079 | 0.044445 |

These observations support learnable structure for these probes on portions of
this sample. They do not prove every generator correct, every task learnable,
or downstream benefit. No acceptance threshold, automatic rejection, resampling,
or mixture update is applied. Full-corpus curves, primary-source equivalence,
foundation-model benefit and online wall-clock admission remain unmeasured.
Fixed-context AUROC/R² reporting is a separate diagnostic and is not duplicated.

Validation executed the complete 100-task runner and the 15 public learning-curve
API tests. A deliberately altered selected task seed was refused before any fit,
retaining the failed ID, zero completed IDs and 99 pending IDs. Static repository
checks passed. This is diagnostic validation, not exhaustive generator acceptance.
