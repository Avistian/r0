# Observation presets in the simple generator picker

Base: `fab36d61` (published integration checkpoint through PR316). The only
runtime change groups existing packaged requests; 30 original observation JSON
requests are newly packaged unchanged. Four observed tree requests were already
present. The catalog public-session test fails before the additions and passes
after; six catalog/tree-presentation regressions pass. No new fast-suite nodes.

`audit/index.json` and one report per request retain all34 actual generation,
original-row inspection and saved-reopen outcomes at seed0/task0. The independent
checks compare final masks/counts, exact saved inputs/targets/scores, schemas and
archive identities. The displayed query label is absent while a context label is
available. All34 pass. Ten ordered requests expose intermediate tables;24 older
requests explicitly retain clean/final buffers and receipts without intermediate
tables. No missing tables or rejected samples are fabricated.

`browser/results.json` retains all34 visible generate → How it works → Inspect
observations → diagnostic truth → open saved dataset → reinspect workflows.
Every interaction is pointer/keyboard; Runtime.evaluate only reads state or
scrolls controls. Zero runtime exceptions. Four screenshots illustrate ordered,
count, simulator-MNAR and sampled observations. Requests remain behind optional
settings. The browser does not claim that every optional numerical control was
exercised, nor that these examples establish downstream usefulness.

Reproduce the headless audit:

```bash
python3 scripts/run_check.py python scripts/audit_explorer_observation_presets.py --out /tmp/observation-audit
```

Run `scripts/observation_presets_explorer_browser.mjs` with CDP port, explorer URL
and evidence folder. The original run used port8796/CDP9251. Both operate on the
same public saved-generation/session paths as the explorer. Complete raw audit
stdout is zipped byte-for-byte; `audit-log-sha256.txt` identifies its uncompressed
content. Archive payloads stay in the local audit output folder rather than being
copied into this evidence directory; the reports retain their relative locations
and the exact source requests remain committed.

Combined makecheck qualification is pending the next integration batch. No hosted
Colab run or foundation-model comparison is claimed. Historical missing-preset
RED output is retained rather than replaced by the final pass.
