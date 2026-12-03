# Batch policy Explorer evidence

`browser.mjs` drives the actual local app with CDP pointer and keyboard events.
DOM evaluation reads state and scrolls elements; it does not invoke click handlers,
assign inputs or call the API. A genuine public-API fixture creates a retained
16-row numerical batch in `/tmp/r0-batch-controls-browser`; the browser opens its
saved archive through the visible form.

The walkthrough covers an explicit hard change, automatic hard sampling with
seeds above JavaScript's exact integer range, saved result activation and exact
replay, disabled Next/nested controls, an exported descendant-function change,
and switching away from and back to the retained family before generating Linear.
`results.json` contains observed pair receipts, selected nodes and actual bounds;
`sampled-receipt.json` retains random-stream receipts. Screenshots show the actual
sampled and soft-change panels. No hosted or downstream learning claim.

`counterfactual-red.txt` is a deliberate rerun with the original causal-worker
dispatch restored temporarily: the public session rejects the batch as unsupported.
This is counterfactual diagnosis, not a claim that the initial test passed fixture
setup before implementation. An initial test fixture used too few rows and was
corrected. One browser run overlapped that deliberate old-dispatch check and
therefore saw the same unsupported-source error; the complete browser was rerun
with the implementation restored.

Source and session checks remain separate from root's combined qualification.
The two public session lifecycle cases are exhaustive and add no default-suite
runtime. Their exact final timing is recorded in `focused.txt`.

Final pointer walkthrough passed, including returning to the retained family and
then generating Linear. The exported ZIP was checked byte-for-byte against all
five original saved pair members; its digest is in `results.json`. A harness
initially expected the lowercase family name in the select and later inspected
the wrong recipe field for Linear; both assertions were corrected against the
actual UI/schema and the entire walkthrough rerun. No product failure was
concealed by those harness corrections.
