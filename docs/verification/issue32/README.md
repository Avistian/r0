# Issue 32 verification

Implementation review evidence is separate from the user-started Colab acceptance
packet. No cloud run, GPU training or paid execution was performed by the agent.

## Reproduction

Use the existing verification environment deliberately (README). A fresh directory
preserves each attempt and avoids relabeling a retry as the original run.

```sh
export UV_CACHE_DIR=/tmp/r0-issue31-uv
export UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 scripts/run_check.py pytest tests/training tests/cli/test_train.py tests/cli/test_train_generated.py
make check
make smoke
```

The public CPU packet (`configs/ci/smoke.toml`) saves one-batch inputs, before/after
predictions and losses, an independently executed uninterrupted/restarted pair,
per-step optimizer/model/RNG comparisons, broken-mask results, partial-write
rejection and tracking-outage traces. Its 211 actual updates comprise 100 overfit,
100 recovery and 11 failure-demonstration updates. Held-out three-seed acceptance
remains NOT_RUN on this CPU path.

## Retained RED evidence

- `red-update.log`: no public trainer existed.
- `red-recovery.log`: updates existed but no checkpoint operation.
- `red-budget.log`: replay incorrectly regained execution allowance.
- `red-pair-accounting.log`: a real verification defect reused the reference prefix;
  the corrected paired procedure executes both prefixes independently. Historical
  191-update evidence does not establish the accepted 211-update CPU packet.

## Independent review and corrections

The first standards review found an unbound destination budget. The specification
review found downtime charged as execution, no early checkpoint phase, and missing
failed-task retention. Public-boundary regression tests reproduce and cover these:
`test_resume_cannot_spend_an_unrelated_runs_allowance`,
`test_interruption_charges_reserved_work_not_disconnected_downtime`,
`test_orderly_stop_saves_completed_progress_before_returning`, and
`test_nonfinite_update_preserves_failing_task_and_previous_checkpoint`.
The original review findings are not relabeled as an original pass.

## Environment boundaries

Seven notebook code cells executed locally, including an ordinary training run and
full archive creation (`notebook-local.json`). Hosted installation, GPU execution,
Drive mounting/recovery, browser rendering and Colab download UI remain NOT_RUN.
The local HTML-file fallback is not browser evidence.

The real W&B 0.31.3 SDK was exercised in offline mode in an isolated overlay
virtualenv, `/tmp/r0-issue32-tracking-env`, with the existing scientific packages
available read-only. Ten steps completed without tracking failures and produced
an `.wandb` offline record. No online tracking or credentials were used.
`test_tracking.py` separately injects a tracking outage and verifies retained local
step counts. Neither check establishes online W&B service availability.

## Initial published head local checks

`make check` passed: 4,187 passed, one skipped, six deselected, one existing
scikit-learn warning; 351.75 seconds. Static checks include strict types, formatting,
lint, module boundaries, checkout/hooks and repository artifact guards.
The focused training/CLI suite passed all 18 tests; complete-suite collection passed.
See `local-checks.json` for retained tails and full-log SHA-256 digests.

`make smoke` passed with 211 physical updates in 13.18 seconds, peak process-tree
RSS 542,179,328 bytes. One-batch query losses before → after were:

| Kind | Initial loss | Final loss | Reduction |
| --- | ---: | ---: | ---: |
| Regression | 0.535580 | 0.0186864 | 96.51% |
| Binary | 1.011965 | 0.0000497087 | 99.995% |
| Multiclass | 1.799790 | 0.0000784363 | 99.996% |

Both classification accuracies were 100%. All 30 compared subsequent recovery
steps and final predictions had maximum difference 0.0, with exact task IDs,
counters, learning rate and RNG. These finite CPU observations do not establish
CUDA equivalence. Raw before/after inputs, outputs and oracle diagnostics are
split by task kind in `cpu-overfit-*.json`; the report retains recovery comparisons.
The deliberately broken mask failed, the clean/restored mask passed, incomplete
checkpoint publication was rejected, and tracking-outage local records survived.

| Evaluation command | Result |
| --- | --- |
| `make eval-smoke` | Unavailable: exit 2, `eval` command is not implemented (T12) |

No protected evaluation files were changed to bypass this unavailable capability.
The initial notebook pinned source `9e64a4a82272ace1c5550af199ff38930f5708c1`.
The startup-correction notebook pinned `ab7e89d24f73ac31ad262b222a8efd0e2a80b79f`, which
preserves worker startup exceptions in the structured report. Its seven cells again
passed locally. The actual notebook start cell also rejected unavailable CUDA before
creating a run (`notebook-cuda-guard.log`). The three public CLI tests passed in
16.78 seconds, including the user-reported CUDA failure regression.
See [the Colab startup incident](colab-startup.md) for user-supplied evidence;
hosted training, online W&B and Drive recovery remain unverified.

#32 remains open until all specified learning/recovery and user-started hosted
walkthrough evidence exists. Forward-pass timings are not training throughput.

## Follow-up after inspecting the full Colab archive

The user-supplied [archive analysis](archive-analysis.md) confirms the binary
acceptance failure. [CPU analysis of saved models](binary-gradient-diagnosis.json)
adds gradient-alignment and deterministic-stream diagnostics without weight updates.
The [next-experiment proposal](next-experiment.md) is not an approved revision.

The duplicate-final-save defect is now corrected in ordinary execution, verification
learning/overfit stages and paired recovery. Public-boundary RED/GREEN checks cover
corrupt-final fallback to a distinct earlier boundary, retained overfit steps75/100,
and retained recovery steps25/50 for both branches. All 21 focused training/CLI
tests passed. Both independent reviewers found no remaining issue in the correction.
Previously discarded checkpoints are not recoverable; the original failed archive
and its acceptance disposition remain unchanged.

The subsequently approved v2 implementation and its notebook receipts are recorded
in [v2 verification evidence](../issue32-v2/README.md).
