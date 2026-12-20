# Review of the proposed training schedule

Two independent read-only reviews examined the branch through
`d12ec148cf68a2377827722ef517deb780c782fc` against the #426 head
`d2ff1d46fa5be0738264b208fcdbc0cdcc3fa328`. Both rejected readiness.
This record identifies what changed after the review. The reviewers
did not certify the revised implementation or the projected bill.

## Standards

1. **Checkpoint order.** The learner could commit a window before
   sending the parent the last input hash. An interruption could leave
   a checkpoint whose final batch had no replay record. Revision
   `b57082e2` persists the learner's own input order, addresses,
   hashes and applicable grant records before publication. A real CPU
   consumer test drops the last response, recovers the checkpoint and
   rejects a changed hash. See [the paired tests](../../../tests/generation/test_graph_supply_pair.py).
2. **Missing routing fields.** Removing all routing metadata from an
   accepted Nine-wide proposal used to skip the audit. Revision
   `a8dc9476` requires the relevant support and rule evidence for
   accepted History and Nine-wide classifiers.
3. **Refusal accounting.** The auditor previously allowed a screened
   refusal to be presented as an unrelated generator refusal. The same
   revision requires the recorded reason and the recorded stage to
   agree. This matters when comparing costs against an unscreened run.
4. **Failure reservations.** The successful and failed receipt readers
   now use the same allocation and cumulative reservation checks. The
   39 completed and five unsuccessful historical A100 records passed
   reinspection with the same retained results. [Reservations](budget.md)
   remain separate from any provider invoice.
5. **Replay ordering.** Previously, two identical sets of batches could
   compare equal in a different order. The CPU replay now requests the
   original sequence and compares it in order. A replay may use a
   different number of workers subject to the same CPU ceiling.
6. **Reproduction steps.** The [additional procedure](reproduce-training.md)
   includes the syntax tree check for moved tests and a 16-slot minority
   sample. The local repeat reproduced the [16 decision records](minority-smoke.jsonl)
   byte for byte.

The review also flagged three design concerns. The plan carries several
policy flags, the two session types repeat some setup guards, and the
paired session reaches into the optimizer to log its rate. These are
maintenance risks. This change keeps the two checkpoint formats separate
and leaves the public policy flags unchanged.

**Standards findings — six, plus three design observations.** Loss of
input evidence at a checkpoint was the highest risk.

## Spec

1. **Compute gate remains open.** [The two-minute synthetic and
   fifteen-minute live intervals](qualification.md) failed the 30%
   minimum. A projected cost or low observed wait cannot override that
   result. The revised long-stage policy also needs live qualification.
2. **Training population.** [The extra support check](screen-supply.md)
   removed 3,277 otherwise admitted examples. Its quotas can agree with
   the source mix while individual functions and difficulty change.
   Treat it as a candidate. Keep the #426 training selection, the
   187:13 engineering test and the additional filtering experiment
   distinct. There is no new model-quality result for this policy.
3. **Table exposure.** With an accumulation target of 128, batches of
   64, 64, 128 and 128 lead to three updates. The order 64, 128, 64,
   128 leads to two. The paired campaign now charges both orders for
   384 tables. Completion requires the full per-head inventory and
   both final validations. This change does not promise equal weights
   across different training orders. [Recovery](stability.md) checks
   exact equality only on the same recorded inputs in the same order.
4. **Missing final evidence.** The durability repair above covers this
   second finding about the same checkpoint boundary. After a restore
   the learner can rebuild a complete committed chain from its journal,
   dropping superseded attempts and retaining the grant allocation order.
5. **Missing plan.** Campaign addresses in the optimizer plan require
   the stage inventory at construction. An incoming campaign case also
   requires it before any tensor copy. Replacing the first input case
   with a legacy one cannot bypass the plan check.
6. **CPU limit.** Workers, optional helper slots and the stage's other
   cores now have a common 64-core limit. Both direct execution and
   restored plans enforce this, including when helpers are disabled.

**Spec findings — six.** The most serious implementation failure was
promotion with an unfinished inventory. The blocking performance result
is still the measured MFU shortfall. No paid runs have tested the new
paired campaign path.

## Paired replay and allocation review

Two further independent read-only reviews of the four commits through
`3173bfa637c75db1aaf69b85b6317dc57da3436e` rejected readiness.
The standards review recorded five findings. The specification review
also recorded five, including three overlapping failure modes.

- After two restores an abandoned branch could replace healthy records.
  A damaged current journal could also block recovery from its healthy
  predecessor. Revision `6e29b105` follows verified prefix offsets,
  checks the committed bytes and preserves the surviving parent.
- Releasing shared storage before a CPU update could let the next worker
  overwrite the batch. The same change transfers ownership before release.
- The long-stage auditor omitted some routing checks and could check a
  previous trace against a new worker limit. Revision `4f6b879a`
  checks every proposal under its recorded settings, including extras.
- A digest supplied by the caller could stand in for observed inputs.
  A short prefix could also claim completion. Revision `b0a72fe5`
  checks prepared pages and allocations. Promotion requires a complete
  declared stage, exact per-head counts and both final validations.

## Follow-up through b0a72fe5

Both read-only reviews still rejected readiness. The standards review had
three correctness findings and one design finding. The specification
review had six findings. New tests reproduced seven failure cases.
They failed before the repair. The four targeted modules had **60 passing
tests** after revision `d42b5f3e`.

1. Mutating a CPU input through its NumPy view did not increment the
   tensor version. The learner now checks a digest of its owned CPU bytes.
2. The next stage could change the allocation. The incoming pair now
   carries the exact layout. B and C check it on a fresh transition.
   A diagnostic prefix must opt into partial training before the first
   update. It cannot be promoted.
3. Rechecking an unfinished input sequence without the approved replay
   could silently downgrade verification. Changed or missing approval
   is now rejected.
4. An out-of-range fit size on a refusal escaped validation. Missing
   routing records could also disappear on arithmetic overflow, and an
   explicitly nonfinite routing score was misclassified. The auditor
   validates fit sizes on refusals and requires routing evidence in both
   failure modes.

The [recovery procedure](receipts.md) separates local tests, replay on
generated tables and evidence still needed on the training host.
The fixes do not supersede either negative performance result.
