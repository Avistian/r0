# Sampled GP policy evidence

The current local-browser result is [browser/results.json](browser/results.json).
It uses the actual publication checkout's explorer on port 8789 and Chromium CDP
on port 9235, with pointer/keyboard actions. Screenshots and the actual downloaded
`causal-intervention-pair.zip` accompany it. No cloud run was performed.

The walkthrough generates a functional GP-root source and verifies:

- Matched interventions with the original complete reference population.
- Fresh interventions with a distinct independent reference population; source,
  reference and intervention population IDs remain distinct as appropriate.
- Before/after traces, pair export, saved reopening, activation and fixed replay.
- Disabled Next/nested controls on the active sampled GP policy.
- Returning from Linear to the GP generator restores its active archive controls;
  switching to Linear and generating produces a different valid dataset.
- Zero browser JavaScript exceptions during the qualifying run.

Run against your own local server and separate CDP session:

```bash
node scripts/gp_sampled_policy_explorer_browser.mjs \
  9235 http://127.0.0.1:8789/ /tmp/gp-policy-evidence
```

Restart the explorer after source/asset changes: its HTML is assembled at server
startup. The separate `browser-stale-server` directory is a nonqualifying attempt
against the earlier server snapshot, not evidence for the final correction.

Two real defects found during integration remain visible:

- `initial-pair-persistence-failure.json` is the original guarded-worker failure.
  The pair comparison returned a tuple of selected nodes while its saved JSON
  contained a list. Returning the JSON-native list fixes pair persistence without
  altering source or comparison identities.
- `browser-initial-family-switch-failure/results.json` and its failure screenshot
  retain the earlier GP-to-Linear transition failure. GP capture listeners now
  check the selected generator before intercepting Generate or Next.

Source/session qualification in the isolated integration checkout passed eight
hard-policy cases (four runtimes × two reference lifecycles), two soft cases
(calibrated and query-derived sources), and one saved JSON-native pair case.
The fast pair case measured 5.33 seconds. Hard cases measured 9.77–10.66 seconds,
except the extended export/reopen/refusal case at 25.43 seconds. Soft cases took
22.35 and 40.47 seconds. The existing public pair matrix also passed 12 cases.
These are focused qualification measurements, not a claim that every matrix
case belongs in the fast default suite or that downstream training benefits.

A subsequent independent review found missing stale-episode transport binding and
early GP dispatch checking. The new public session regression first failed
(stale replay did not raise), then passed in 0.16 seconds with unchanged source,
view and artifact bytes for five actions. `stale-transport-binding.json` records
a separate Node VM check of the actual request wrapper; it is not browser proof.
The full browser walkthrough predates this narrow guard correction.
