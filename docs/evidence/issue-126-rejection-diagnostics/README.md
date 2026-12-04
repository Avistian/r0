# Authenticated source-rejection diagnostics

Implementation checkout: `feat/explorer-rejection-diagnostics`, based on integration
`128a1743`. No integration checkout edits or cloud calls were made.

## What the panel proves

The new public `generation.explain_requested_task` quality adapter first validates
the exact request and every retained attempt/filter through the existing quality
custody validator. It then replays the selected retained source, constructs its
expected returned task and compares every task field before disclosing anything.
There is no filter refitting. Attempt reasons, retention coins and frozen OOB
statistics come from validated receipts, not an explorer acceptance heuristic.

Charts replay the first retained candidate and compare its context distributions
with the returned task's context distributions. These are whole-candidate retries,
not row filtering. They are not a pooled distribution of every rejected attempt.
Other rejected arrays are not shown. Feature-column projection is explicit: a
removed original column has no invented replacement chart. Legacy filter policy
statistics can use all rows/query labels; context policy statistics use only
context positions. Both charts exclude query values and labels. Exhausted final
returns are labeled not accepted. Source acceptance does not prove usefulness.

## Verification

- `red.log`: a real context-only, signal-check-enabled generation failed archive
  validation. The frozen filter decoder incorrectly replayed full arrays even
  though the source filter had been fitted only on context rows.
- `green.log`: 12 focused diagnostic/requested-inspection/training-boundary cases
  pass after the narrow context-subset decoder correction.
- `final-tests.log`: 15 diagnostic/quality-retry/requested-inspection cases pass,
  including exact histogram counts against independently regenerated context
  buffers; wrong requests, changed targets/statistics and stale episodes refuse;
  saved/opened tasks require their effective request; replay cannot refit filters.
- `projection.log`: an additional real accepted-column-pruning case passes;
  the original constant feature remains visible and the removed returned feature
  is explicitly unavailable. Only the approximately three-second context case
  enters the default fast manifest; other cases remain focused/exhaustive.
- `browser.log` and `browser/results.json`: actual pointer/keyboard walkthrough
  covers accepted context and legacy filter records, exhausted returns, actual
  histograms/JSON downloads, and reopening an archive followed by request file
  upload. Active episode identities stay unchanged; zero JS exceptions.
  Screenshots were visually inspected.

The `requests/` fixtures are real source-quality requests built through the public
constructor. The browser uses the normal training sampler textarea, not hidden
API substitution. Its exported `browser/effective-request.json` includes the
explorer's actual run-header overrides and is the file used for saved inspection.

## Limits and unsupported cases

Request JSON is capped at 2MiB, diagnostic responses at 1MiB and the request output
budget. The source validator enforces retained attempt/source admission. All
filters are frozen replay; diagnostics run synchronously under supplied request
caps, outside the generation timeout. Upload changes only the diagnostic draft.

Plain tasks, TabICL-specific retry envelopes and aborted-run sidecars are reported
as unsupported by this panel. Larger source retries remain subject to existing
resource admission. This is not a training filter, scientific qualification or
completion of the whole exploration ticket. Full integrated `make check` remains
the parent workflow's pending gate; training/evaluation smoke commands are not
implemented on this base.
