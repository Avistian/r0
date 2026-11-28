# Recorded failure stages and typed reasons

New per-task failure events retain `generation-failure-v2`, a stage, reason and
exception class alongside the existing task ID and bounded error text. Events
are flushed before the coordinator continues. The original exception type and
traceback remain available to direct generation callers; stage marking does not
wrap or replace the exception.

Stages distinguish `source-generation`, `observation`, external `producer`, and
`producer-validation`. Source generation includes construction, calibration and
row evaluation; this version does not yet split those internal steps. An external
producer's returned task is separately checked against its request before saving.

Typed reasons currently cover aggregate joint-graph resource admission and
retained raw-draw limits (`resource-limit`) and the functional/pipeline finite-
moment certificate checks (`uncertified-moments`). These exceptions remain
`ValueError` subclasses. A Python `MemoryError` is also a resource failure if the
process remains able to record it. No classifier guesses categories from English
exception messages. Other errors are `unclassified`; older events without stage
metadata report `unknown:unclassified`. Partial/malformed v2 metadata is rejected.

`inspect_coverage_shard` and `inspect_coverage` expose
`failure_events_by_stage_reason`. These counts describe **recorded events**, not
unique failed tasks. Explicit retries add events; historical failures remain
counted after a later successful commit. Existing unresolved/recovered/pending
identity counts remain separate. Default resume does not retry failed IDs.
Completion summaries without failure logs can establish failed IDs but cannot
supply invented event counts or categories.

The candidate portfolio's calibrated-exponential rejection was reproduced at
source ID 203. Its input certificates were unbounded with all polynomial moments;
that alone cannot certify exponential moments. The existing guard remains in
place. Failure to certify is not proof that the actual distribution has infinite
variance. No draw, calibration population, activation or seed was substituted.
The diagnosis is retained in ignored
`docs/evidence/issue-30-campaign-candidate/moments-diagnosis.log`.

Task 203 was subsequently admitted by the stronger
[Gaussian exponential-moment proof](issue-28-exponential-moments.md). It is no
longer used as an expected rejection fixture. A Gaussian double-exponential
chain remains uncertified and now exercises the target-normalization guard's
`MomentCertificationError` category through a producer failure. The guard keeps
its existing message and `ValueError` compatibility. Historical failure records
remain historical; current acceptance does not delete them.

Focused checks exercise actual resource and certification failures through guarded
campaign shards, durable reason counts, unchanged default resume, observation
arithmetic failure and producer identity mismatch. Prior calibration and raw-draw
checks cover the exception-subclass change. Saved five-cell failure evidence and
reports live in ignored `docs/evidence/issue-30-failure-categories/`.

Final enclosing raw-ledger admission also raises `GenerationResourceError`, so
exhaustion discovered after construction is counted as a resource failure rather
than an unclassified exception. Its regression check first reproduced the wrong
exception type, then verified the typed failure leaves the retained records and
RNG state unchanged and permits a subsequent valid admission. The raw-ledger and
failure-accounting suites passed 25 focused checks. RED/GREEN logs are retained
in ignored `docs/evidence/issue-30-campaign-admission/`.

This is not complete M30-03 acceptance. Pre-admission configuration failures,
process death and archive/storage/time-limit termination remain distinct from
recorded per-task failures. Other kernels still need explicit typed reasons;
construction/calibration/evaluation sub-stages and transformation counters remain
open. Queue/consumption events depend on #33. This change neither adds automatic
replacement draws nor guarantees accepted-output quotas for a 100M proposal plan.

## Computed nonfinite activation outputs

`NumericalGenerationError` distinguishes nonfinite arithmetic from resource
admission and finite-moment certification. It remains a `ValueError` subclass.
The causal activation evaluator raises it for nonfinite computed outputs and
input/output affine rescaling. Nonfinite caller-supplied inputs and invalid
mathematical domains remain ordinary validation errors. This first numerical
category does not cover every other kernel yet.

These events use `generation-failure-v3` with reason `numerical-nonfinite`.
Previously supported categories retain their v2 representation. Readers accept
both versions; they do not reinterpret old `unclassified` messages or rewrite
sealed failure history. A numerical reason in a v2 record is rejected rather than
silently changing the meaning of that version.

The V3 campaign's real source task 287 (`structural.mlp.wide-noisy`) reproduces a
nonfinite `relu_power` output. A guarded run now retains the numerical category
and the original error text; coverage aggregates it as
`source-generation:numerical-nonfinite`. Default resume leaves the failed task and
its event untouched. Historical V3 pilot evidence still correctly reports its
original `source-generation:unclassified` event. Its later replacement remains a
separate proposal, not a retry or repair of task 287.

The change does not clamp values, weaken moment checks, alter random draws or
retry the generator. RED/GREEN evidence is ignored under
`docs/evidence/issue-30-numerical-rejections/`.
