# Categorical mixtures selecting quality-retry components

A public `categorical_source_request` can now select a `source_quality_request`
component. This closes the previous explicit “outer failure-custody binding”
refusal. The supported order is **categorical mixture outside quality retry**.
It does not add arbitrary nesting or a quality wrapper around categorical mixtures.

Successful artifacts retain the outer selection and complete inner quality
receipt. Request matching verifies the selector before recursively validating
its selected effective request. Exhausted valid tasks stay delivered with
`accepted_by_source=False`; the online stream refuses to acknowledge them as
trained. Fresh-mixture admission delegates to the underlying quality source;
a fixed frozen recipe does not become fresh merely by adding retries. The admitted
v2/v3 native, native-vector and converted construction paths are different: their
controller explicitly re-addresses construction seeds per task and attempt, so
these paths qualify as fresh once their source adapter admits them.

Aborted quality candidates carry a `categorical-quality-aborted-v1` envelope in
both online exceptions and durable saved failure sidecars. It includes the outer
request digest, exact selector receipt, task identity and unchanged inner abort
payload. The inner payload retains its own effective-request digest, attempted
seed, previous rejected prefix and any projection candidate. Resume verifies
both request layers and refuses missing, changed or cross-bound evidence. The
encoded outer envelope consumes the existing reserved evidence budget. Plain
non-categorical quality failure payloads and sidecar versions remain unchanged.

Observed quality tasks retain the inner source seed needed to replay original
observation truth. Selector replay uses the quality wrapper's episode identity;
it does not rewrite the inner record or privileged buffers. Full quality receipt
validation remains at the generation request boundary.

## Retained finite witness

[Manifest](research/categorical-quality-custody/manifest.json) was written before
all twelve requested task IDs. The [summary](research/categorical-quality-custody/summary.json)
records six accepted tasks, three exhausted tasks retained, and three aborted
requests with sidecars; none are pending or silently replaced. Saved and online
records agree, including canonical JSON failure envelopes. Failed online cursors
remain unadvanced; every saved request resumes with zero attempts. All training
counters remain zero.

The independent checks reconstruct the selected component from the retained
integer ticket interval and recompute each outer request digest. A two-column
fixture cannot meet the explicitly requested minimum of three active columns,
providing a literal exhaustion control. An extreme-noise numerical refusal is a
retained operational failure control, not a proposed training regime. Exact
failure occurrence is evidence for these fixed seeds, not every possible draw.
Run `scripts/categorical_quality_walkthrough.py --out NEW_DIRECTORY` through
`scripts/run_check.py python` to reconstruct the finite witness.

The initial walkthrough assertion compared Python tuple-containing receipts with
JSON lists directly. That authoring attempt remains local at
`/tmp/issue29-categorical-quality-witness`; the corrected independent comparison
uses canonical JSON and wrote a separate v2 directory. No production draw law or
seed was tuned. Numerical runs were not repeated for later formatting changes.

## Verification boundaries

Public constructor/run/archive/online/resume RED cases first demonstrated the old
admission refusal, wrong outer abort binding, freshness refusal, observed-seed
mismatch and missing online selector evidence. GREEN cases include rechecksummed
outer selector/hash and inner hash/prefix corruption, exhausted-task training
refusal and unchanged failed cursor replay. Tests use actual public generators,
not mocks of internal sampling/filter functions.

This PR is published as a draft until the integration checkout completes literal
`make check`; the narrow parent branch predates the fast default runner. Focused
regressions, static gates and normal commit hooks are recorded in the PR body.
Training/eval CLI smoke remains NOT_RUN where those commands have not landed.
These are custody and lifecycle checks, not scientific usefulness or downstream
training-benefit evidence.
