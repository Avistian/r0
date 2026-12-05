# Generator and Explorer repair validation

This repairs the functional defects discovered by #348 and tracked in #349, on
the local working tree based on `f49c5d9be5d55fdc40dab1c4af9742add0bc8570`.
It is not a merged-release or predictive-quality claim. A compact, published
[evidence packet](generator-validation/README.md) includes logs and browser captures;
the full historical audit archives remain local.

## Changes

- Ordered observation source custody now distinguishes the outer family receipt
  from the source record captured before observation. The complete family request
  is still authenticated by generation and requested inspection.
- Requested inspection authenticates mixture/family/construction receipts, restores
  the observed source, replays its frozen recipe, compares every source buffer and
  metadata field, and replays observation. Only authenticated transport receipts are
  removed from the temporary inspection copy. Archives are unchanged.
- Missing-value graph inspection now restores the original structural graph and
  displays observation probabilities, masks and observed inputs (`null` for missing).
  These are replay/custody nodes, not invented structural causal edges; MCAR is not
  shown as caused by the target. Ordered stages retain their authored order.
- Explorer's saved graph worker uses the same authenticated request path, including
  mixture-wrapped families. Feature count and prediction task remain editable.
  A further browser-found defect is fixed: replay/open now rebuild the graph when
  the mechanism view is visible, instead of leaving that view empty.
- Flat categorical mixtures admit 256 components instead of 64. The existing
  task-addressed integer selector is unchanged; 48 families × three tasks now fit.
  A 144-component generation/save/load/replay test passes; 257 is refused. The complete 144-component
  diagnostic request also parses and roundtrips (`outputs/issue349-fix/broad-144.json`,
  382106 bytes, execution NOT_RUN). This
  does not add nested mixtures or establish that a broad mixture fits memory caps.
- Local generated `outputs/` are excluded from Git, preserving historical evidence
  while keeping generated snapshots/probe scripts outside authored source checks.

## Retained RED/GREEN evidence

`outputs/issue349-fix/` contains the failing ordered-generation, observed-inspection,
saved-worker, large-mixture and mixture-trace logs, and their passing counterparts.
The regression tests cover both observation orders across regression, binary and
multiclass; MCAR on dense networks and soft trees across all three tasks; save/load,
exact replay, and rejection of changed family receipts, inputs, masks and outer
selector tickets. Existing construction/observation metadata tamper tests also pass.

The original #348 outputs and report are unchanged. Fresh runs use different paths:

| Run | Attempted | Saved | Generation refusals | Inspection errors |
| --- | ---: | ---: | ---: | ---: |
| `outputs/issue349-audit` | 191 | 177 | 14 | 0 |
| `outputs/issue349-compositions` | 35 | 35 | 0 | 0 |

Combined: **212 saved of 226 attempts**. Four previously failing ordered-observation
attempts now save; both formerly failing MCAR traces now inspect. The fresh runs
also completed 19 exact-address replay checks and 20 scheduled inspections.
Every job finished within its audit watchdog; no replacement draws or hidden retries.

Separate inspection of the historical saved archives passed **62/62**, covering
all **46** catalog families that had produced an archive, including non-default
graph functions, parent compositions, fitted trees and direct forests. This checks
backward inspection compatibility; it is not fresh generation of those archives.
Runner: `scripts/audit_generator348/inspect_saved.py`.

Actual Chromium walkthroughs, screenshots and result JSON are retained in
`outputs/issue349-fix/browser-families/` and `browser-replay-green/`. They cover editable
features/task type, explicit and sampled causal graphs, networks, fitted/direct
trees, changing shape draws, exact replay and next-task behavior. Four additional
browser cases cover dense/soft-tree MCAR and both ordered observation pipelines.
Replay and open both assert nonempty rendered graphs, not just successful backend
responses. The pre-fix failure is in `browser-replay-red.log`. Screenshots were
visually inspected. No browser JavaScript exceptions were observed.

## Resource limits and remaining scientific work

Of the 14 generation refusals, two deliberately used a one-byte limit. The other
12 reproduce the original resource admissions: full I2 (3), network hyperprior
width (3), quadratic/product/motif graph envelopes (4), and retained parent-law
raw-draw records (2). The full I2 and hyperprior families produced no archive in
this three-address panel. These are **not repaired by clipping, resampling, dropping
families or silently changing source laws**. Broad-mixture admission remains HOLD.

To change an envelope explicitly, use the Explorer's causal caps and the editable
mechanism JSON, or construct a new versioned request. Network hyperprior admission
also uses `max_hidden_width`, `max_hidden_blocks`, matching template `limits` and
`raw_limits`; changing only the output archive cap cannot authorize a larger source.
Graph construction and retained raw records have separate budgets. Any bounded
alternative law must be named and evaluated as a different prior.

No cloud, training, real-data download or paid execution was performed. There is
no new evidence of transfer benefit, superiority, paper equivalence, or 100M-task
readiness. #36/#37 retain their learner, benchmarking and scale prerequisites.


## Live delivery

The loopback Explorer on port 8765 was restarted with the repaired code. Its actual
active archive was captured before restart and reopened afterward with the same
episode identity. The live graph endpoint validated 56 nodes. See
`outputs/issue349-fix/live-before.json` and `live-after.json`. Refresh the browser
for the updated page and session token; saved datasets remain on disk.

Training and evaluation smoke targets are NOT_RUN: the current CLI has no `train`
or `eval` commands, so the repository's T7/T12 conditions are not met. CLI evidence:
`outputs/issue349-fix/cli-help.log`.


## Final checks

`UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv make check` completed with
exit code 0: **4153 passed, 1 skipped, 6 deselected**, one sklearn warning, in
294.48 seconds of tests. Formatting, lint, strict typing and all four import
boundaries passed. Raw log: `outputs/issue349-fix/check-delivery.log`.
The large-mixture test is additionally covered by the separate 14-test categorical
suite (`mixture-green.log`); observation/request regressions passed 20 tests
(`mixture-trace-green.log`). JavaScript syntax checks and `git diff --check` passed.
An intermediate superseded check ended with signal 15; it is not counted as a pass.

Final source inventory SHA256:
`cb8eb4aee924d9a98a6aedf3017eaee00144999a8363a633677635d25725ca88`.
Inventory, full source snapshot, working-tree diff and artifact hashes are in
`outputs/issue349-fix/delivery-manifest.json`. At the time of this validation the changes were local and uncommitted. The
subsequent PR publishes the implementation and compact evidence packet; full raw
archives remain local. See the PR for commit and CI status.


## PR preparation verification

The PR splits freshness classification, family replay and browser action handling
into helpers to comply with the repository's per-file limit. Public behavior is
preserved. The 144-way mixture regression is now in the fast suite. Fresh
`make check` passed **4154 tests, 1 skipped, 6 deselected**, exit 0. Both actual
Chromium walkthroughs passed again after the extraction, including visible graphs
after replay/open. Published evidence is in `generator-validation/check-pr.log`,
`pr-browser-observations.json` and `pr-browser-families.json`.
