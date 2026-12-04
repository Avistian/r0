# Finite r0 readiness corpus

The corpus driver supplies a reproducible **1,000-request diagnostic experiment**
for the offline LightGBM/linear report. It does not represent every paper generator,
choose a production mixture, or certify native generator correctness. Its source
identity is `finite-r0-readiness-v2`; every recipe remains explicitly qualified.

## Fixed design before execution

Each request has a stable ID, seed, family, task type, feature count, shape and noise
regime. All episodes have 256 rows: 192 context and 64 query. Seven families cycle
across regression, binary and three-class tasks, yielding 47–48 requests per
family/task-type pair. Feature counts vary among 2, 8 and 32. Tree depths vary
between 2 and 4; network hidden widths between 8 and 16. Shape fields irrelevant
to a family are omitted from its aggregate strata, rather than presented as
realized architecture variation.

| Family | Explicit bounded construction |
| --- | --- |
| Linear | Existing Gaussian linear recipe; all declared features active. |
| Polynomial | Existing degree-three recipe, 256 independent calibration rows. |
| GP | Existing exact RBF GP, 32 calibration rows; no approximation substituted. |
| Network | Dense Xavier-normal/tanh network, no dropout, one hidden layer. |
| Direct | One balanced recursive tree, Gaussian scalar/vector leaves, explicitly `r0-extension-v1`. |
| Oblivious | One shared-split-per-level tree; sampled feature indices, thresholds in [−1,1], Gaussian vector leaves. Explicit r0 comparison law, not the complete I2 sampler. |
| Fitted | DT regressor on 128 independent synthetic random-target rows; exported scalar/vector score mechanism. Full fitting receipt retained alongside the archive. |

Regression noise ratios are 0 or 0.5. Classification separation is 3 or 1. These
are named lower/higher-noise regimes, not prior judgments of hardness. Direct,
oblivious and fitted vector scores use the existing task adapter for multiclass
outputs; they are not advertised as native classifier leaves or source-profile
reproductions. No categorical or missingness transformations are included.

Fifty IDs are selected with seed zero before generation, and those IDs are assigned
two features for the gallery. The remaining requests retain varied dimensionality.
This is a designed gallery subset, not the fifty best-looking or easiest tasks.
Use the default seed zero in the readiness report to preserve those same slots.

## Run and inspect

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/generate_readiness_corpus/run.py \
  --out /tmp/readiness-corpus-new

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/offline_task_readiness/run.py \
  --manifest /tmp/readiness-corpus-new/request.json --out /tmp/readiness-report-new

python scripts/run_check.py python scripts/generate_readiness_corpus/summarize.py \
  --corpus /tmp/readiness-corpus-new --readiness /tmp/readiness-report-new \
  --out /tmp/readiness-summary-new
```

All destinations must be fresh. `--count` on the generator admits 1–1,000 requests;
it does not silently reduce the default experiment. The driver writes the complete
manifest, source/driver fingerprints and all-PENDING ledger before construction.
It preflights every unique authored configuration shape using one representative
seed, retaining ADMITTED/REJECTED outcomes. This constructs bounded mechanisms,
including independent fits, but does not establish seed-wide numerical correctness.
A preflight rejection leaves requested episodes PENDING and stops the run.

During generation every request becomes SAVED or FAILED, with its exact error or
source/archive identity. No retry or replacement occurs. A failed generation run
still has an inspectable manifest: the offline reporter must include all requested
IDs, including missing archives, rather than reporting only successes. Automatic
resume is not implemented. Fitted construction receipts and all source archives
remain separate from learner metrics.

The summarizer joins **every** frozen request to generation and report states.
Per-family CSVs split results by task type, noise regime, dimensionality and
applicable depth/width. They retain requested/generated/reported/failed/pending
counts, model availability, defined/undefined metric denominators and metric
ranges/medians. R² and AUROC are never averaged together. Separate files bind
source/driver/manifest hashes, baseline protocol, backend versions and parameters.
The gallery and full per-task predictions remain in the offline report packet.

## Rejected first design and interpretation limits

The first driver accidentally requested multiclass vector leaves under the default
scalar-only `mitra-prose-v1` direct profile. The generator correctly rejected those
requests: the pilot saved 240 of 252 and rejected 12; the frozen first 1,000-request
run saved 953 and rejected 47. Those manifests, errors and driver snapshots remain
retained as rejected corpus-authoring evidence. Version two explicitly selects
the existing r0 extension profile; it does not weaken the source-profile guard or
silently reroll failed tasks. Focused tests cover both admission and refusal.

Probe success is independent of native label/path/export correctness. Negative
scores, absent classes and undefined metrics remain valid report outcomes.
Classification uses real probabilities for AUROC, not hard labels. No automatic
filter is derived from these scores. The measured run shared a host with concurrent
repository tests; its timings are not uncontended production throughput, GPU-step
comparisons or cost estimates. Downstream benefit remains NOT_MEASURED.
