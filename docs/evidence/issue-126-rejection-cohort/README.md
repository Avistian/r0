# Saved cohort qualification

Publication base: PR320 `0e28d210`. The initial public tests failed with
`KeyError: 'rejection_cohort'`: the existing action returned only its active
single-task report. Six publication-focused cases now pass: two real accepted/
exhausted cohort cases and four existing single-task cases. See `focused.txt`.
The new tests retain partial and all-unavailable entries, independently compare
each report with the public inspector, verify all task/attempt/context-row
counts, and retain duplicate/stale refusal plus byte-for-byte source preservation.
No test is added to the fast default manifest.

`fixture.py` creates two genuine exhausted saved returns before inspection.
`browser.mjs` then uses actual pointer/keyboard events to open one task, inspect
both saved tasks plus one missing archive, select the other task's charts,
download JSON, refuse a path escape, and verify the active dataset is unchanged.
DOM evaluation reads state and scrolls elements; it does not assign controls or
call app actions. `browser.json`, `cohort.png` and the downloaded
`rejection-cohort.json` retain the result. `source-preservation.json` confirms
archive/receipt contents and modification timestamps did not change.

All-discarded pooled distributions remain unsupported. The visible histograms
are per-task first-versus-returned context summaries, not reconstructed arrays
for other discarded candidates. No training, hosted, quality-benefit or population
representativeness claim is made. Combined root qualification remains pending.
