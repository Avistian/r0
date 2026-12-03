# Combined explorer qualification through PR321

Exact source: `99fa3c7ebe0cda6926c878a2c8201b4aa7bca011`.
Includes PR317–321, preceding explorer slices, and the historical soft-tree
fixture portability repair. No PR was merged to main.

37 focused tests pass: GP-bound chains and traces, whole-source population
XGBoost policies, exact constructor transport, and request-bound rejection views.
The original per-slice matrices and historical failures remain retained.

Fresh local server8797 / Chromium CDP9252 loaded this exact source:

- GP chain: three origin/current/current steps, actual 37-node scoped trace,
  preserved clamp, original rows9/2/9, exact JSON download, save/open/replay/reset,
  invalid-draft rollback and family-navigation restoration all pass.
- Rejection dashboard: accepted context-only, legacy all-row and exhausted-return
  workflows pass with actual context histograms and explicit acceptance states.
  Saved-archive reopening requires the effective request; file upload validates
  the same task. Active episode identities stay unchanged.

Scripts use pointer/keyboard actions, read-only browser evaluation and scrolling;
request-file upload uses Chromium's file-input command. Zero runtime exceptions.
The scripts are `scripts/gp_chain_explorer_browser.mjs` and
`scripts/rejection_explorer_browser.mjs`, accepting CDP port, server URL and output
folder. Oversized JSON downloads are byte-exact ZIP members with original byte
counts and SHA256 in `packed-downloads.json`.

`make check` passed every static gate and **4,102 tests**, with 1 skipped,
2 deselected and 1 warning in 316.20s (5m16s). This is pytest time, excluding
preceding static checks. Concurrent CI-repair validation jobs were active during
parts of this run; it is not an uncontended speed benchmark. It misses the
five-minute default-suite target. The measured follow-up applies only `fast-selection.txt` to the same source:
**4,104 passed in 265.32s (4m25s)**, 1 skipped, 6 deselected. It keeps four complete
workflow tests exhaustive and adds six existing fast public witnesses.
`fast-default-after.log` retains that actual run. Static-check time is excluded.
The full timing difference is not attributed solely to selection because the
earlier run was contended. No generator or test implementation is changed by
the selection follow-up.

Hosted Colab and downstream training benefit remain unverified. Archive source
integrity, local browser behavior, CPU portability fixtures and scientific
usefulness are separate claims.
