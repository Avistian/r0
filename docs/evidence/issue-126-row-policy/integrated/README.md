# Combined explorer verification

Source `962fadebf917e79bf8b076f7ec02cdd1b0bc0828`, containing the integrated
changes through PR #310. No remote branch or PR was merged into main.

`make check` passed: **4,096 passed, 1 skipped, 2 deselected in 277.67 seconds
(4m37s pytest time)**, with all static gates passing too. The full command also
includes static-check time. The separate 16-case focused run covered the new
population bindings, row policy backend and chain session workflows. Logs retained.
Training/evaluation CLI commands remain unavailable; prior attempted commands
are retained in earlier evidence, not rerun or reported as training results here.

## Actual browser workflows

A fresh server loaded this exact source on port 8794; Chromium used CDP 9249.
All interactions below used actual pointer and keyboard events. DOM evaluation
read state or scroll positions; it did not set controls, open details or click tabs.

- Row-policy: opened genuine saved raw/query sources, drafted typed policy
  locations, sampled comparisons, downloaded complete pairs, activated the
  after-side and replayed the same identity. All controls, details and inputs
  were navigated with pointer/keyboard. Both cases passed, zero JS exceptions.
  This strengthens the earlier hybrid browser harness, which opened details,
  assigned input values and selected its tab through DOM evaluation.
- Chains: manual integral float values survived textarea editing, row changes,
  generation and later soft policy edits; three ordered origin/current steps,
  native source, explicit failure preservation, export, reopen, replay, reset
  and family switching passed with zero JS exceptions.
- Simple generation: initial controls remain compact; generation, manual shape,
  exploration tabs, saved family drafts, comparison, download and reopen passed.
- XGBoost/TabICL: fixed/source/population presets rendered retained trees with
  strict equality-right routing and exact response downloads, preserving source
  identities; zero JS exceptions.

Commands use the repository browser scripts with the three arguments
`9249 http://127.0.0.1:8794/ <evidence-directory>`:
`simple_explorer_browser.mjs`, `intervention_chain_explorer_browser.mjs`, and
`xgboost_tree_explorer_browser.mjs`. The row workflow is retained as
`row-browser.mjs` beside this document. Copy `source-fixtures/*` into the server's
output root first; these are synthetic archives for task IDs 41 (plain) and 83
(query), not externally downloaded data.

Screenshots, reports and actual downloads are in their named directories.
JSON downloads larger than the repository text-file cap are preserved byte-for-byte
inside ZIPs; `packed-downloads.json` records original member names, byte counts
and hashes. Nothing was omitted to fit the cap.

This qualification excludes subsequent PRs #311/#312 and remaining lifecycle
work. It is local evidence, not hosted Colab/GPU acceptance or training benefit.
