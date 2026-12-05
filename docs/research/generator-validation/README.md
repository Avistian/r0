# Generator repair evidence

This packet records the local work described in
[repair validation](../2026-12-05-generator-repair-validation.md).
`check-delivery.log` is the pre-PR source validation: 4153 passed. The PR additionally
adds the existing 144-way mixture regression to the fast suite; its final check is
recorded in `check-pr.log`: **4154 passed, 1 skipped, 6 deselected**. Logs are retained outcomes, not a substitute for rerunning tests. Published copies
normalize trailing whitespace; the original logs remain in local outputs.

- `ordered-red.log`: ordered family generation fails before the repair.
- `inspection-red.log` and `worker-red.log`: observed/saved trace failures.
- `mixture-red.log`: 144-component admission fails before expanding the bound.
- `mixture-trace-green.log`: 20 passing observation/request tests.
- `browser-replay-red.log` / `browser-replay-green.log`: rendered-graph regression.
- `audit-summary.json`: every remaining refusal in the fresh 226-task schedule.

![Editable multiclass causal family](causal-family-multiclass.png)

![Observation graph remains visible after replay and open](ordered-observation-after-open.png)

Browser reproduction requires Node with built-in WebSocket and a Chromium instance
with remote debugging on port 9247. Start an isolated Explorer on port 8766 using
`scripts/explore.py --out outputs/browser-new --port 8766`, then run:

```sh
node scripts/explorer_family_walkthrough.mjs outputs/browser-family-proof
node scripts/explorer_observation_walkthrough.mjs outputs/browser-observation-proof
```

The observation runner reads the published fixture
`tests/fixtures/family-browser-cases.json`, identical to the inputs used for these
screenshots. It checks DOM graph presence after replay/open and exact recipe replay.
Runtime download paths and browser profile directories must be local and disposable;
do not reuse someone else's active browser session.

The PR browser rerun after the helper extraction is recorded in
`pr-browser-observations.json` and `pr-browser-families.json`; the screenshots
above are from that rerun. No JavaScript exceptions were observed.
