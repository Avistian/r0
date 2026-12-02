# Offline task readiness diagnostics

`scripts/offline_task_readiness/run.py` assesses already-saved synthetic tasks with
real LightGBM and linear models. It is an offline report, separate from native
label/path/backend correctness oracles and from foundation-model training.
Good probe scores do not establish paper equivalence or downstream benefit.

## Explicit requested denominator

Create a manifest before running the report:

```json
{
  "version": "offline-readiness-request-v1",
  "tasks": [
    {"id": "example-001", "archive": "saved/tasks.zip", "task_id": 0}
  ]
}
```

Paths resolve relative to the manifest. Each ID and archive/task-ID pair must be
unique. The manifest admits 1–1,000 requests, never silently truncates them, and
retains failed archive loads and unavailable metrics. Source identities and
archive hashes remain recorded even if later preprocessing fails. Duplicate
reported source identities are counted separately from requested identities.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/offline_task_readiness/run.py \
  --manifest request.json --out readiness-new --train-rows 128 --holdout-rows 64
```

The output must not exist. `request.json` freezes the requests and gallery slots;
`progress.json` starts every ID as PENDING and atomically records each terminal
REPORTED/FAILED state. A failed request makes the completed command exit nonzero.
There is no resampling, automatic retry, task filter or silent replacement.
Per-ID files live under `tasks/`, preserving the output metadata namespace.
An interrupted run retains its explicit pending denominator; automatic resume is
not implemented. Do not silently rerun only successful requests.

A REPORTED task means the report was constructed, not that every learner fitted,
every metric was defined, or the task was accepted for training. Each model has its
own available/unavailable/failed status. `summary.json` retains metric values,
quantiles, defined/undefined counts, model-state counts, descriptor distributions,
source/version identities and zero foundation-training consumption.

## Fixed context-only protocol

The first 512 context identities are eligible; a fixed seeded permutation chooses
disjoint fit and holdout sets of the requested sizes. The requested
sizes are never shrunk. No query features, query labels, privileged scores or
mechanisms are used in model fitting, preprocessing, scoring or selection.
Overlapping context/query identities are rejected.

Both models use the same fitted encoding: train-only median imputation and
standardization for numeric features; train-only imputation and one-hot encoding
with ignored unknown categories for declared categorical/binary features. At most
32 input and 256 encoded features are admitted. An undeclared schema is treated
as numeric for the model but reported as unknown categorical share, not as a
measured zero. Missingness and class balance use only the bounded context.

- Regression: Ridge (`alpha=1`) and LightGBM regressor; retained original-unit
  holdout predictions and R². Constant holdouts have null R² with an explicit
  reason; they are not silently assigned 0 or 1. Negative scores are retained.
- Classification: logistic regression (`C=1`, at most 200 iterations) and LightGBM
  classifier; actual class probabilities, declared order, observed class coverage,
  accuracy and binary AUROC or multiclass macro one-vs-rest AUROC. Missing holdout
  classes make AUROC undefined. Single-class training folds are unavailable, not
  silently replaced with a supposedly fitted model.
- LightGBM uses 32 estimators, 15 leaves, depth 6, 63 bins, learning rate 0.1 and one
  CPU thread. All realized estimator parameters and warnings are retained.

This is one fixed context holdout per task, not the public repeated
`probe_learning_curve` protocol and not a causal learnability certificate.
Convergence/numerical failures remain visible. Archive reads are bounded to 64 MiB
compressed and 128 MiB expanded per local runner archive; only one task is scored
at a time. The timing field includes loading, preprocessing, fitting and report
construction, not isolated generator throughput.

## Gallery and review

Up to 50 requested IDs are selected uniformly **before** loading or fitting using
the fixed report seed. Failed/non-2-D slots remain visible rather than being
replaced. `gallery.html` plots observed context features and labels; axes and colors
scale per panel and point tooltips retain exact values. Missing-coordinate rows
are counted as unplotted. `gallery.json` retains the plotted data independently of
the viewer. No query labels appear in either artifact. Browser rendering has not
been separately verified; numeric reports remain inspectable without a browser.

A 1,000-task request can supply the guide's finite distribution/gallery scale,
but its coverage depends on the explicitly chosen corpus. Merely requesting
1,000 tasks does not certify every generator or paper profile. The initial local
harness validation used the 48 saved tree/control tasks from
[the controlled difficulty study](https://github.com/Avistian/r0/pull/163), plus targeted
binary-score, constant-holdout and failed-request checks. That study is not the
1,000-task corpus. Query-mutation checks establish the data boundary separately
from native generator correctness. Production online throughput, GPU performance,
source fidelity and downstream training benefit remain unmeasured or unverified.
