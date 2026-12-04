# Before/after declared mixture plans

Actual local explorer browser via `scripts/mixture_comparison_explorer_browser.mjs`: 60/40 to 30/70 quotas; differing plan totals; a changed source request under the same key; added/removed strata; exact-plan JSON download; invalid comparison clears the export. No active dataset is created, and no browser exceptions occurred. Screenshots inspected. The plan fixtures use task IDs above 2^53; raw document strings remain exact.

Six public-session tests pass, covering the same quota/denominator/source/large-ID cases and malformed documents. All six enter the default fast manifest and each call measured below 0.005 seconds on the final run. Pyright, Ruff and JS syntax checks passed. Integrated check/smoke/evaluation remain the root integration responsibility.

Only declared plan allocation changes are compared. No plan is installed, no tasks generated or filtered, and no training effect is measured. Positive share displacement summarizes quota-share changes; source changes with identical keys and shares are reported separately.
