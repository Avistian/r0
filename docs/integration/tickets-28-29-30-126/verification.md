# Consolidation verification

Fresh local execution on the consolidated source, December 4, 2026.

| Check | Result |
| --- | --- |
| make check | PASS: 4,107 passed, 1 skipped, 6 deselected; 245.11 seconds for tests; all static gates passed |
| Exhaustive eight-shard suite | RUNNING; final receipt will replace this status before merge |
| Simple explorer browser | PASS: generation, comparison, download, saved reopen, family draft restoration |
| Catalog browser | PASS after verifier repair: await both loaded catalogs and include request presets; causal/network generation and restored settings |
| Tree response browser | PASS: direct/probability/fitted/soft responses, unchanged active episodes and exact JSON downloads |
| Observation preset browser | RUNNING; final result required before merge |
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
