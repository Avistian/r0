# Combined explorer qualification through PR316

Source: `5441451a436db961b77ea176f6b0eeb5d1f72652` on the local integration branch.
This includes PR311–316 and all earlier explorer slices. No PR was merged to main.

The 25 focused retry-tree, catalog, support-reference, frozen-population and
sampled-XGBoost regression cases passed (`focused.log`).

Fresh local server on port8795 and Chromium CDP9250 loaded this exact source.
Both retained scripts use actual pointer/keyboard actions; evaluation reads state
and scrolls controls. Six browser scenarios pass with no runtime exceptions:

- Two historical compiled snapshots disclose missing source-tree provenance and
  retain working network graphs and exact response-curve downloads.
- The receipt-backed soft preset exposes its actual gates and probability paths.
- Retried TabICL and TabForest preserve original component inputs and respond to
  explicit inspection caps; default-cap refusals remain visible.
- An 80-owner forest keeps all160 trees, displays four trees for selected original
  owners, and evaluates the actual component owned by original row79.

The scripts are `scripts/tree_portfolio_explorer_browser.mjs` and
`scripts/retry_tree_explorer_browser.mjs`; pass CDP port, server URL and output
folder as positional arguments. JSON downloads exceeding the text-file limit are
stored as byte-exact ZIP members; `packed-downloads.json` records size and SHA256.

`make check` passed every static gate and the default suite: **4,100 passed,
1 skipped, 2 deselected, 1 warning in288.87 seconds (4m49s)**. This timing is
pytest elapsed time, excluding preceding static checks. `make-check.log` retains
the complete output. Training/evaluation CLI smoke commands remain unimplemented
as recorded in earlier qualification. These checks do not establish hosted Colab
acceptance or downstream training benefit.
