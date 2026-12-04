# Row-owned sampled policy explorer evidence

Publication parent: backend e9813313 (#308), itself stacked on #300.
Local CPU explorer on port 8789; separate Chromium CDP port 9235.
No hosted/GPU runs or downstream usefulness claims.

`results.json` records actual raw and fixed-calibration query-derived cases.
The browser opens genuine saved sources, prepares typed policy addresses,
samples and saves comparisons, downloads a comparison bundle, opens the sampled
after-side, and checks exact replay and disabled Next. Screenshots show the
comparison controls and active result. Full source and draw receipts are in the
exported query comparison bundle. Query bounds use its retained current population.

Public session tests additionally check full original source preservation,
actual forest extrema, original-row trace order, pair reopening, stale action
refusal with unchanged artifact listing, and nested-policy refusal.
These expensive saved lifecycle tests remain exhaustive, outside the fast suite.

Initial test RED was the old explicit unsupported row-population policy refusal.
A later stale-artifact fixture assumed only a ZIP existed; the save API also
writes a JSON companion. The assertion now compares actual before/after listings.
No backend side effect was caused by the stale request.

Final focused session result: 2 passed (plain 14.49s, query 47.55s).
Ruff and Pyright passed; JS syntax passed. Mandatory commit hooks are required.
Integrated make check and broader coexistence validation remain with the lead.
