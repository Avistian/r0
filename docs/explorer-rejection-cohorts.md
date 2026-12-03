# Compare retained source rejection effects across saved tasks

Under **How it works**, expand **Source rejection and returned-candidate
diagnostics**. Supply the original effective request, then open **Compare an
explicit saved task cohort (optional)**. Enter one to four addresses in **Saved
task addresses JSON**, each with `archive` relative to the Explorer output
folder and an exact decimal `task_id`. Use **Inspect saved cohort**.

Every available task is authenticated through the existing public
`generation.explain_requested_task` interface. The full returned task and all
retained source/filter decisions are validated. Inspection does not refit a
filter, generate replacement tasks, change a policy or replace the active task.
The shared request must describe every selected task; incompatible tasks remain
visible as unavailable entries rather than being silently omitted.

The summary separates requested, inspected, unavailable, source-accepted and
exhausted tasks. Acceptance/exhaustion denominators are inspected tasks, while
reason counts use all retained attempts of those tasks. Exhausted final returns
are not accepted. The context-row totals sum first/returned rows across inspected
tasks; they are not pooled histogram counts or evidence of training consumption.

Choose **Saved task to display in the charts below** to inspect its original
first-candidate and returned-context histograms. Each task retains its own axes,
category labels, original-column mapping and source identity. The table shows
first/returned feature counts, but changes can involve a different mechanism;
they are not automatically a within-mechanism causal effect. Removed columns
remain unavailable rather than being imputed. **Download cohort reports and
exact request** preserves the complete report, including unavailable entries.

Admission bounds are four task addresses, eight retained attempts and 1024 rows
per inspected task, 16 MiB input archive/receipt bytes, 2 MiB request JSON and
8 MiB result JSON. Inspection is synchronous; these are resource admission
bounds, not a wall-clock guarantee. A stale active-view request, escaped path or
duplicate task/episode is refused without writes. Other per-task validation
failures are retained in the report and excluded from inspected-task denominators.

## Exact issue #126 disposition

| Requirement | Supported scope |
| --- | --- |
| Original-versus-returned distributions | First attempted and returned context distributions for each authenticated task; now selectable across a bounded saved cohort. These are whole-candidate retries, not row filtering. |
| Rejection effects | Actual reason counts, accepted/exhausted returns, feature counts and context-row denominators. Valid exhausted/weak cases are retained. |
| All-discarded pooled distributions | Unsupported by the current public report. Other rejected candidate arrays are not exposed; no guessed arrays or histogram rebinning is used. |
| Cross-task categorical/feature pooling | Deliberately unsupported. Equal column indices do not establish equal meaning across different generated mechanisms. |
| Training benefit or consumed shares | Not measured by these artifacts. Source acceptance does not establish either. |

This is not a claim that the underlying source data are fundamentally lost.
`generation/lib/quality_retry.py` retains each source recipe and validates every
attempt through `quality_record_matches`; its internal
`quality_sources.replay_quality_source` can replay those sources. The public
`quality_requested_inspection.explain_quality_requested_task` intentionally emits
context distributions only for the first candidate and final returned task.
Exposing every discarded attempt would require a separately bounded public
report with schema-aware comparison and qualification; this PR does not add it.
TabICL retry records and aborted-run sidecars remain separate, unsupported inputs
for this panel. An explicitly selected cohort is not a representative sample of
the entire generator population and does not estimate an unbiased filtering law.

See the [Explorer guide](explorer-guide.md#inspect-source-rejection-decisions).
