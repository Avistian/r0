# Tree and forest request presets

The 32 small tree/forest JSON configurations in `configs/generation` are included in
the primary generator picker, packaged unchanged for the shared local/Colab page.
Source file attribution and the complete original request remain in optional
preset settings. Frozen requests retain their mechanism; sampled requests keep
their source sampling laws. Source targets and supplied probabilities are shown
without inventing probabilities where the generator does not provide them.

## Browser evidence

`results.json` and one actual screenshot per preset record **32/32 passing**
visible keyboard/pointer generation cases. Run:

```sh
node scripts/tree_presets_explorer_browser.mjs 9231 http://127.0.0.1:8774/ /tmp/tree-evidence
```

The initial run passed 22 cases and failed ten. Those failures remain in
`historical-failures/`. They exposed three defects:

- Parsing and reformatting frozen JSON in JavaScript changed `0.0` to `0`, breaking
  strict decoder contracts. Original JSON text is now transported intact.
- Missing inputs were rejected by summaries or misread as native graph metadata.
  Missing cells are now JSON null; numeric/categorical summaries show observed,
  missing and total counts, including all-missing columns. Scatter plots disclose
  omitted points; no null-to-zero plotting or hidden imputation occurs.
- A coverage plan was incorrectly sent to the single-request decoder. Its preview
  now uses the real online quota/midpoint scheduler. The selection receipt shows
  planned allocations and source addresses, not accepted or consumed shares.

A failed readout now restores the previous active session, and generator selectors
are disabled while an action is active. The source preset text stays distinct from
random-training-sampler explanations.

## Automated checks

19 focused tests passed: request inventory/raw JSON preservation, active-session
rollback, online training parity, exact coverage-schedule/online-stream parity,
and missing-value display with actual observed/measured/quantile tree generation.
Existing inspection/native tests also passed during missing-value qualification.

These captures verify dataset creation and exploration, not full rendered tree
workbench coverage. Tree diagrams/paths, deeper observation-stage views and the
rest of #126 remain tracked separately. Hosted interactive Colab remains PENDING.

The later full-stack `tabicl-large-tree-cpu.json` qualification request (up to
60,000 rows, 900-second budget) is excluded from the quick-start picker. It can
be supplied manually through request settings on a backend supporting it.
Coverage open/replay/next browser checks pass; large integer receipt identities
are retained exactly as strings for browser display.
