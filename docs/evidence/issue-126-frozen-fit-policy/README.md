# Frozen population policy explorer qualification

Backend source: 69506a53 (parent sampled-XGBoost admission #312). No UI changes.
Local CPU explorer 8789; separate Chromium CDP 9235.

The retained browser harness uses pointer and keyboard events for every user
interaction: opening saved-data details, entering archive/task IDs, selecting
the compare tab and node, editing channels, selecting policy/reference profiles,
preparing and adding a typed address, sampling, inspecting rows, downloading and
reopening the comparison. Runtime.evaluate only reads state/DOM and scrolls the
requested visible control into view. No programmatic clicks or input assignment.

`results.json`: PASS, exact whole-source retention in both policy request and
runtime base, original-row trace order, exported bundle and exact pair reopening;
no browser runtime exceptions. Screenshots show the saved controls and trace.
The retained source is split to keep each review artifact below 20k bytes:
`retained-source.json` contains every source field except `fits` and
`parameter_samples`; restore these from the correspondingly named JSON files.
The complete unmodified source is also inside the downloaded pair bundle.

Initial harness input failure is retained as `initial-harness-input-error.png`:
Ctrl+A lacked its CDP virtual key code, appending `[0]` to `[0]`; the application
refused the invalid JSON. Correcting the keyboard event produced the PASS run.
This was a harness input defect, not a generator failure.

Public session test `test_frozen_batch_policy_saved_session` passes (8.70s),
verifying actual construction, guarded comparison, save/reopen and full retained
source. It remains exhaustive. Backend matrix and outer-admission suite: 18 pass.
No automatic refit, support-only, actual batch-pass, hosted/GPU or training-benefit
claim follows from this qualification.
