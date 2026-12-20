# Implementation review and follow-up

Two independent read-only reviews covered the 243 files in
`d2ff1d46fa5be0738264b208fcdbc0cdcc3fa328...ccb0b38209b48d178e1af6439bbaa991912864e8`.
This record separates static findings at that revision from later fixes
and empirical checks. It follows the [earlier review](review-initial.md).

## Standards

1. **Category domains.** The Equal-weight path inferred a vocabulary
   size from all rows. Its encoder already learned the category mapping
   using only the labeled context. Revision `157a6205` now reads the
   domain from the feature schema. An unseen query value cannot change
   that domain. A code outside the declared domain raises an error.
2. **Missing comparisons.** The offline auditor supplied passing defaults
   for absent raw and routing fields. Revision `9de887b2` requires all
   four checks for a completed scheduled comparison. It still accepts
   an explicitly matched refusal before observation and the separate
   direct mechanism protocol. Replaying all 2,565 full-width and 2,670
   variable cases reproduced the existing reports byte for byte.
3. **Live summary.** A passing historical summary could omit a failing
   stage in the combined qualification. Revision `bb75a6da` includes the
   three live stages whenever the packet is present. A fixture reproduces
   false positives on both strict wait and inclusive MFU cutoffs.
4. **Calibration.** The [resident fit](resident_fit.py) recovers the
   coefficients from 130 of 160 observations. The [queue calibration](windows.md)
   shows the additional one percentage point of timing allowance.
5. **Module tests.** Direct model and prior contract tests now live under
   their respective test directories. Integration checks stay with the
   generator. Moving the tests left all 416 test function bodies and
   decorators unchanged, verified by Python syntax tree comparison.
6. **Evidence directory.** The [producer example](../../../scripts/graph_supply/README.md)
   writes attempts under ignored `docs/evidence/`. The initial working
   files used an ignored `outputs/` tree. Only curated summaries belong
   in this verification directory.

The review also reported four possible design issues. The measured
capacity calculation is now shared. The regional optimizer mismatch
was real. The worker and auditor now agree on fused AdamW. The
historical shared-backbone route specifies Muon. All 39 completed
and five rejected A100 packet reports reproduced byte for byte.
The remaining suggestions involved shortening schedule access and
bundling four workload arguments. I kept independent schedule checks
in the receipt readers and the explicit parameters in transfer code.
Changing these calls alone would provide no throughput evidence.

## Spec

1. **Paired validation.** Revision `fa32455b` adds a [guarded
   two-specialist session](stability.md). The measured speed trials
   predate that controller. The production validation panel still
   needs to be selected and frozen.
2. **Long-stage quotas.** The original long-stage sampler had too few
   imbalanced binary tasks. Revision `a8d78a70` makes the verified
   [balance policy](balance.md) available in the actual training
   windows and includes its version and slot assignments in the digest.
3. **Mixed-shape batches.** Revision `48ef2c6d` enables the two
   qualified partial checkpoints in the [training schedule](../../../scripts/graph_supply/measured_batches.py).
   Storage includes all features and labels. Earlier trials retain their
   own sizing policy.
4. **Shared architecture.** A shared-backbone option was retained for
   the requested later comparison. The measured baseline still uses two
   [specialists](architecture.md). No paid shared-backbone trial ran.
5. **Damaged current checkpoint.** The backup could be loaded but a
   subsequent save still failed. Revision `5b09890a` permits replacing
   the damaged generation only after restoring the backup of the same
   index. The [three-stage recovery exercise](guarded-recovery.csv)
   continued training and published a new generation.
6. **Replay timing.** An earlier winning attempt arriving late could
   trigger an unsaved grant. An earlier arrival could omit a saved one.
   Revision `3f0e9e5a` honors the recorded grant set exactly once in both
   cases. The tests cover the choice at the last attempt on a page.

**Review totals.** Standards had six documented findings and four
design questions. The most serious evidence issue was passing a missing
comparison. Spec had six findings, four rated high priority. Unsafe
recovery and missing validation were the highest risk to training.
The review correctly rejected production readiness. The [MFU gate](qualification.md)
still fails.
