# Local mixture-accounting walkthrough

`results.json` records a successful real browser run against the publication
checkout's local server on 2026-12-03. No dataset was active in the explorer.
The script created a genuine two-stratum coverage campaign with six planned
candidates and committed two shards through `run_coverage_shard`. It also consumed
two items from a real rank-1-of-2 `OnlineCoverageStream` to create a checkpoint.
One item was acknowledged as used for training solely to exercise the recorded
consumption field: no model or optimizer ran, and this is not evidence of training.

The pointer/keyboard walkthrough checked:

- Saved artifacts: 2 committed / 6 planned, 4 pending; both committed candidates
  have unassessed source acceptance, not automatic acceptance.
- Rank checkpoint: 2 acknowledgements / 3 planned rank positions; global prefix
  4 / 6; checkpoint-recorded consumption 1 / 2 acknowledgements.
- Queued and cache counts remain unavailable.
- Downloaded JSON matches the displayed report and retains the original checkpoint.
- A `../outside` campaign path is refused and stale result content is hidden.
- Every campaign file's SHA-256 and modification time remains unchanged during
  inspection. No browser JavaScript exceptions occurred.

`fixture.json` retains the plan, public saved report and checkpoint;
`artifact-snapshot.json` retains the inspected file hashes and modification times.
`mixture-accounting.json` is the actual browser download. The PNGs show successful
accounting and the path refusal.

To repeat with a running local explorer and a separate Chromium CDP session:

```bash
node scripts/mixture_accounting_explorer_browser.mjs \
  9234 http://127.0.0.1:8788/ /tmp/new-mixture-evidence /tmp/new-mixture-data
```

Start the explorer with `--out /tmp/new-mixture-data --port 8788`; point Chromium's
`--remote-debugging-port` at 9234. Use a fresh output directory. The script runs
its Python fixture through `scripts/run_check.py`, so it uses the repository's
existing environment or explicit `UV_PROJECT_ENVIRONMENT`. Local server/browser
processes used for this evidence were stopped afterwards.
