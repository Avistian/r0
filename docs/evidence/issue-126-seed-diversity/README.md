# Across-seed comparison evidence

The actual browser walkthrough in `browser/results.json` generated two explicit
seeds above JavaScript's safe integer boundary, kept them distinct in requests
and results, parsed the real JSON download, and verified the active dataset was
unchanged. It then ran two actual invalid generator requests and retained both
failure outcomes and worker attempt references. No browser exceptions occurred.
Screenshots and the exact successful download accompany the receipt.

Public session tests: **4 passed**. Real guarded-generation cases took 5.04s,
5.02s and 2.51s respectively; the admission-only case was below 0.005s. The valid
constant causal graph remains saved and reports two nodes, one parent edge and
zero constant-baseline loss. The no-success campaign returns both failures.
The large-seed test checks saved effective requests and exact report JSON.

The initial public test failed because the new action was absent. The subsequent
implementation and focused suite passed. These checks do not claim broad seed
coverage, training benefit, external consumption or cloud qualification.

To reproduce, start a separate local explorer and Chromium CDP session, then:

```bash
node scripts/seed_diversity_explorer_browser.mjs \
  9235 http://127.0.0.1:8789/ /tmp/seed-comparison-evidence
```

Only the tiny admission test is suitable for the already tight default-suite
budget; retain the genuine generation matrix as focused/exhaustive qualification.

The small publication branch repeats the public suite: 4 passed, with actual
generation calls 5.22s, 4.99s and 2.69s; admission remains below 0.005s.
`publication-browser/results.json` is a second actual browser PASS on that
publication base, with its own screenshots and exact JSON download.
