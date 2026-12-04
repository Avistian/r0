# Typed-parent local browser qualification

Real Chromium/CDP interaction against the local explorer from the publication
worktree, using its pending typed-parent changes. This is source-snapshot browser
evidence; it does not claim an already committed head or hosted Colab execution.
The inspected source hashes are retained in `source-hashes.json`.

The main picker exposed all 12 combinations: TabICLv2, MITRA2 and r0 extension,
each with functional, native, native-vector and converted families. Four visible
pointer/keyboard walkthroughs covered every source and family:

| Source | Family | Result |
| --- | --- | --- |
| TabICLv2 | functional | PASS |
| MITRA2 | native | PASS |
| r0 extension | converted | PASS |
| TabICLv2 | native-vector | PASS |

Each loaded the optional topology controls, checked explicit parents and source,
applied controls without changing the retained request version, explicitly
adopted the displayed causal caps, generated/saved a dataset, inspected the
retained construction, reopened the archive and replayed the saved record.
Episode identity survived open and replay. No JavaScript exceptions occurred.
`results.json` retains each source/family, episode identity and relative archive.

The examples have 16 rows, three nodes, latent width one, one observed feature,
Gaussian linear mechanisms, two calibration rows and max aggregation. Their
2/3/9 GiB causal caps are conservative **admission bounds**, not measured peak
memory. Peak memory is `NOT_MEASURED`. Caps are never silently adopted. These
narrow examples retain editable source-specific controls; they are not full-prior
samples, paper reproductions or downstream training-benefit evidence.

The screenshots show the final native-vector dataset and its optional parent
controls. They were captured from the same live browser after the walkthroughs;
full-page captures remain in `/tmp/r0-typed-parent-browser-evidence` locally.

Run against a separate existing Chromium CDP endpoint and local server:

```sh
node scripts/typed_parent_explorer_browser.mjs 9234 http://127.0.0.1:8788/ /tmp/r0-typed-parent-browser-evidence
```
