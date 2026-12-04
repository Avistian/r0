# Consolidation verification

Fresh local execution on the consolidated source, December 4, 2026.

| Check | Result |
| --- | --- |
| make check | PASS: 4,107 passed, 1 skipped, 6 deselected; 245.11 seconds for tests; all static gates passed |
| Exhaustive eight-shard suite | PASS: 9,204 passed, 1 skipped; 9,205 cases executed exactly once across eight shards |
| Simple explorer browser | PASS: generation, comparison, download, saved reopen, family draft restoration |
| Catalog browser | PASS after verifier repair: await both loaded catalogs and include request presets; causal/network generation and restored settings |
| Tree response browser | PASS: direct/probability/fitted/soft responses, unchanged active episodes and exact JSON downloads |
| Observation preset browser | PASS: all 34 generated, inspected and reopened through visible controls; zero runtime exceptions |
| Sampled generator walkthrough | PASS: eight saved tasks replay exactly; resume generates zero duplicates; separate explorer replay/export passes |
| make smoke | UNAVAILABLE: train CLI is not implemented (T7); attempted and exited 2 |
| make eval-smoke | UNAVAILABLE: eval CLI is not implemented (T12); attempted and exited 2 |
| Hosted Colab | NOT_RUN |
| Training benefit | NOT_MEASURED |

The initial catalog verifier failed at `11 != 12`: it checked before asynchronous
catalog initialization and omitted request presets from its expected total.
Its corrected execution passes using visible pointer/keyboard interactions.
A separate browser retry lost its server connection after the execution environment
changed; the local server was restarted with durable log redirection and the browser
checks rerun. These failures were not counted as passes.

Raw current-session logs and screenshots are retained under
`/tmp/r0-consolidation-*.log`, `/tmp/r0-browser-*.log`,
`/tmp/r0-consolidation-exhaustive/` and `/tmp/r0-consolidation-browser/`.
Imported historical logs elsewhere in the repository retain their original scope.

[Fresh causal dataset browser capture](causal-browser.png) and
[tree response browser capture](tree-browser.png) retain visible results.
The numbered browser artifact manifests bind the local raw downloads/screenshots.

The first exhaustive process was interrupted by SIGTERM (exit 143) before a
receipt, with no reported test failure. It is not a pass. A fresh durable run uses
`/tmp/r0-consolidation-exhaustive-final/`; its final receipt is reported below.

The README tutorial was checked against the actual controls and browser-tested
with its 0.5 noise comparison, dataset download and saved reopen. Published text
logs strip trailing whitespace; the original logs remain at the local paths above.

Final exhaustive reconciliation: [summary and receipt hashes](exhaustive-summary.json),
[runner output](exhaustive-run.log), and all eight shard logs alongside this file.
Runtime source is `3d8b12f0`; the following commit adds only README/tutorial and
verification artifacts. All static gates also passed on the consolidated source.
