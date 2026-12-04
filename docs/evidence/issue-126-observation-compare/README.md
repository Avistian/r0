# Observation comparison evidence

`browser/results.json` records actual local browser controls on the publication
checkout, with screenshots and the downloaded diagnostic JSON. The walkthrough
checks MCAR probability zero and one, MAR and MNAR-target extreme logits, a
missing latent-driver refusal, exact retained ordered replay, and a declared
measurement-scale change on the same source. It verifies active identity and
privilege controls and captures JavaScript exceptions.

The first run in `initial-harness-preset-assumption` passed the mask controls and
download but stopped because the harness expected an ordered preset in the
menu. That preset was not packaged. The corrected walkthrough pastes the actual
repository RunRequest through the existing training sampler settings. This is a
harness correction, not an application defect.

Public tests exercise real source generation, saved/online ordered observations,
archive reopening, mutation refusal, deterministic extreme counts, latent-driver
custody, and read-only session behavior including stale episode IDs. The source
backend also passed projection correspondence refusal. The publication backend
lacks the public projection stage, so that one case is explicitly skipped there.
No test or count establishes downstream training benefit. No cloud run performed.

Reproduce the browser with a separate local explorer/CDP instance:

```bash
node scripts/observation_compare_explorer_browser.mjs \
  9235 http://127.0.0.1:8789/ /tmp/observation-comparison-evidence
```

Restart the explorer after changing assets: its HTML is assembled at startup.

Publication focused result after the integrity correction: 6 passed, 1 capability skip. Total test call time
was under 0.1 seconds; the slowest case was 0.04 seconds. Actual browser PASS,
zero JavaScript exceptions, and the diagnostic JSON download was parsed and
checked against the active source identity.

The browser walkthrough preceded a narrow unobserved-source integrity correction.
A new public test first demonstrated acceptance of modified source inputs, then
passed after full frozen replay validation. The final focused suite also checks
false limits refusal. No browser repeat is claimed for that later validation-only
change; normal unobserved and observed public-session flows still pass.
