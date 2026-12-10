# Issue 31 verification

Model/source commit: `d4092bfa17da3f28b581f968ec2dcf6350b3dcae`.
The notebook pins this immutable implementation. All evidence is local CPU unless
explicitly stated otherwise. No training, GPU job or paid service was run.

## Reproduction

Use the existing verification environment deliberately, as in the repository README.
The retained execution used:

```sh
export UV_CACHE_DIR=/tmp/r0-issue31-uv
export UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
make check
make smoke
make eval-smoke
python3 scripts/run_check.py pytest tests/model -q
python3 scripts/run_check.py python scripts/learner_walkthrough/run.py --out /tmp/learner-forward-fresh
python3 scripts/run_check.py python scripts/learner_walkthrough/coverage.py --out /tmp/learner-coverage-fresh
python3 scripts/run_check.py python scripts/learner_walkthrough/notebook.py --out /tmp/learner-notebook-fresh
```

Choose fresh output directories. Pyright's interpreter probe was blocked inside
the sandbox; repository checks were run with the normal host interpreter available.
No dependencies were installed or editable environment metadata changed.

## Evidence boundaries

Final `make check` passed on the committed implementation: **4,168 passed,
1 skipped, 6 deselected**, with all static gates green. See `check-final.log`.
This is the repository fast suite; exhaustive CI is separate. The remaining
commit adds the pinned notebook, teaching excerpts and verification receipts only.

- `red-forward.log` and `red-reload.log`: missing public implementation before the
  forward and save/reload slices. `green-model-final.log`: all 15 model checks pass.
- `red-masked-display.log`: a real rendering defect when the original padded input
  was used to count retained rows. Inspection now captures its exact retained view;
  the renderer consumes that view directly. The regression test is included.
- `mutation-*.log`: temporary query-attention and all-rows-normalization defects
  each make the existing isolation test fail. Both mutations were reverted before
  the final green run. Reproduce by changing ICL keys from `rows[:c]` to `rows`, or
  numeric context fitting from `view.context` to `rows`, then running the named test
  in the logs. These are deliberately incorrect changes, not alternate designs.
- `cpu-measurements.json`: committed-model parameter count, five ordinary forward
  timings per task, inspection/save timing and Linux process-wide peak RSS. RSS
  includes imports and generation; it is not incremental tensor memory.
- `notebook-local.json`: all nine notebook code cells executed locally. This used
  the local environment branch of setup and the HTML-file fallback because IPython
  is not installed. Hosted setup, Drive, download UI and browser rendering: NOT_RUN.
- `committed-example-replay.json`: the three committed bundles replayed without
  training or regeneration, with hash verification and output comparison.
- The committed [41-case matrix](../../learn/0031-coverage.json) was regenerated on
  the model commit and matched byte-for-byte: 40 VERIFIED forward/chunking witnesses,
  one REJECT for overflow in extreme-target original-unit decoding. Full raw matrix
  artifacts remain at `/tmp/r0-issue31-evidence/committed-coverage`; the script
  reconstructs them. The finite matrix does not establish exhaustive combinations.
- `check-before-display-fix.log`: 4,167 passed, 1 skipped, 6 deselected before the
  final rendering regression was included. This is historical, not final-head evidence.
- `smoke.log` / `eval-smoke.log`: both exit 2 because `r0 train` and `r0 eval` are
  not implemented (T7/T12). Loss summary and evaluation table are UNAVAILABLE.
  The forward walkthrough is not relabeled as training/evaluation smoke evidence.
- `historical-walkthrough-*.log`: rejected 12-row generator request and overly
  strict float64-default comparison. The corrected walkthrough generates 16 rows,
  explicitly selects four queries, and uses the declared float32-computation
  tolerance (rtol 1e-5, atol 1e-6) for decoded float64 values.

The full repository's formatting gate also required a whitespace-only adjustment
inside `docs/research/2026-12-05-dataset-breadth-estimate.md`; its content and calculation
are unchanged. Source-policy, fixture, local notebook, hosted execution and training
quality evidence remain distinct. This PR does not close hosted verification or #32.
