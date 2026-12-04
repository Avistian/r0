# Support-only frozen policy explorer qualification

Parent d71609e5 (#314); local CPU explorer 8789 and separate Chromium CDP 9235.
No UI source change. No automatic refitting or hosted execution.

The retained browser harness performs every user interaction through pointer or
keyboard events. Runtime.evaluate only reads state/DOM and scrolls the visible
control into view. It opens the saved source, selects a fitted node and typed
source-reference policy, samples and saves, inspects rows 15/0, downloads the pair
and reopens it. No programmatic clicks or input/textarea assignments.

`results.json`: PASS, no runtime exceptions, exact source retention in request
and runtime base, original-row trace order, downloaded archive and pair reopening.
Current query seed/task 43/47 is distinct from retained original fit 37/41.
Reference bounds use current query streams; no fit input or parameter sample
changes. Full fit and parameter receipts are retained in the downloaded bundle.

The source JSON is split for bounded review artifacts. Restore `fits` and
`parameter_samples` fields in `retained-source.json` from the correspondingly
named JSON files. No field was omitted from the combined record.

Public saved-query session test passes (5.36s). Backend support reference plus
existing sampled-population and frozen-population regressions: 52 tests pass.
The backend adversarial fixture includes nonzero structural innovations and an
ordinary functional RNG reference whose extrema differ from the actual support
reference. It checks fit inputs against original context rows, distinct current
query identity, both partition captures and split capture, saved replay, tamper
refusal and pre-restore budget rejection. Independent hard references and
incomplete reference rows explicitly refuse. Soft policies preserve the original
fit and query root without computing a hard-bounds reference.

Actual batch fit-and-emit graphs, population XGBoost and automatic refitting are
separate remaining work. None of these checks measures downstream usefulness.
