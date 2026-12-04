# Retained adaptive history qualification

Publication base: PR304 `dd46dd93`. Only the adaptive helper, action dispatch,
optional mixture-panel controls, tests and guide are added. Combined root
qualification remains pending for this slice.

Initial public-session RED: `mixture_view` refused the new request with
`ValueError: mixture accounting requires plan_json text`. After implementation,
`focused-publication.txt` records eight new cases and six existing comparison
cases passing. The literal oracle independently expects probabilities 1/2,1/2
then 3/5,2/5, quotas 5/5 then 6/4, and exact probability deltas 1/10,-1/10.
Its feedback hashes are intentionally unauthenticated; the UI labels it
arithmetic-only. The separate genuine two-artifact sealed round commits one
artifact per stratum and correctly retains 1/2,1/2 probabilities.

`fixture.py` documents public API fixture preparation, including sealing before
inspection. It is not called by the Explorer action. `browser.mjs` then uses
actual CDP pointer/keyboard events to open a saved dataset, inspect both evidence
modes, download exact JSON, reject a path escape and preserve the active episode.
Evaluation reads DOM/state and scrolls elements; it does not assign controls or
call app actions. The initial browser harness tried to open a nested closed
summary before its parent; it was corrected to open outer summaries first and
the entire walkthrough rerun.

`arithmetic-history.json` and `verified-history.json` are real browser downloads.
Screenshots show their corresponding tables and evidence labels. `browser.json`
records the final assertions and downloads; `source-preservation.json` confirms
all pre-existing sealed-source file bytes and modification timestamps remained
unchanged. Missing-lock admission is separately tested so verification cannot
create a new lock through the backend's existing-seal check.

No policy was installed or advanced by inspection; fixture construction is
separate. No training, GPU, cache, live queue or downstream-benefit evidence is
claimed. All new tests remain outside the fast default manifest.
