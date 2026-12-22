# Main launch review and dispositions

Two independent static reviews covered `git diff 8abd3150...d9301373`,
12 commits and 47 files. **Both rejected that revision.** The findings
below preserve the two assessments. The follow-up column describes
subsequent changes and decisions. It does not imply a second reviewer
approval, hardware qualification or permission to launch.

## Standards

| Initial finding | Follow-up |
| --- | --- |
| **Blocking.** `pretrain/launch.py` and `rehearsal/launch.py` allowed direct provider submission via `shared.provider()` and `runner.spawn`. AGENTS and [ADR 0004](../../adr/0004-guarded-agent-compute-lane.md) require a guarded workflow, kill switch and CPU smoke. | Removed the main submission path. Both legacy dispatcher and remote entry reject either campaign marker. Tested valid and incomplete identities. The guarded workflow still needs a compatible trainer and time limit. |
| **High.** `if index != len(rows)` in `pretrain/launch.py` treated every reservation as a completed segment. [ADR 0014](../../adr/0014-training-run-and-checkpoint-identity.md) and [ADR 0009](../../adr/0009-results-are-committed-files.md) require distinct attempts under a persistent run identity. | `pretrain/attempts.py` separates a scheduled segment from its attempts. An explicit local preview can follow an identified, terminal interruption. The old charge remains. |
| **High.** In `pretrain/handoff.py` a crash between `folder.rename(old)` and `new.rename(folder)` could leave no active committed checkpoint, contrary to ADR 0014. | Restore the parked parent on recovery. Verify installed bytes first on duplicate delivery. Test both sides of the directory switch. |

The reviewers also recorded five design judgments.

1. Worker, operator and audit switched between two ways to recognize a
   main packet. They now use `budget.main_packet`. The untrusted archive
   has yet to load at the remote entry, so it checks both markers directly.
2. Engine and readiness repeated the checkpoint plan binding. Both now
   use `Campaign.bound_plan`.
3. Forecasting and call partitioning repeated the 15% slowdown arithmetic.
   Both now use `forecast.stressed_seconds`.
4. The progress function read through the trainer and first optimizer
   parameter group. The progress line and historical LR field now use a
   single read in `progress.current`. The learner API remains unchanged.
5. Eleven fixtures repeated the test import path setup. The opt-in
   `pretrain_scripts` fixture now restores it after each test.

## Spec

| Initial finding | Follow-up |
| --- | --- |
| **High.** “30% MFU and <5% wait gates.” The final call could succeed without checking either because readiness ran only on continuation. | `audit_result` checks every returned segment. Completion also requires final counts, CPU review and optimizer restart. |
| **High.** “Lets get ready for the main launch.” A single charged failure blocked both resumption and a new attempt. | Named interruption handling preserves the original reservation, checks the same parent and assigns a fresh attempt ID. Execution still requires a future guarded lane. |
| **Medium.** “Allow up to four disjoint draws per graph and report both counts.” The audit summed graph counts without independently checking address reuse across segments. | The operator verifies each window's disjoint range, slot, attempt and overflow grant. The learner also checks the cumulative feature fingerprints. |
| **Medium, scope.** “Save checkpoints and run full reviews separately.” Removing earlier reviewed snapshots restricts rescoring. | Kept the prior explicit “last 3 checkpoints + best dev checkpoint” requirement. Preserve pending reviews and verified scores for released snapshots. Older released weights cannot be rescored from the working set. |
| **High.** “$1250 maximum.” Creating a job directory before a refused reservation could prevent a corrected attempt. | The offline command creates no run or ledger. An optional private packet directory is separate from the run. There is no local paid path. |
| **Medium.** “More clear logs about performance.” The shown wait pass used total elapsed time while the gate used active time. | The indicator and gate share the active denominator. Segment elapsed time is labeled separately. A slow checkpoint cannot turn a 20% wait into a pass. |

The $1,250 limit applies to the contemplated main training run. The
$608.98769380 in older, sealed maximum reservations is a separate
experiment history. If the limit were cumulative across research and
training, none of the three plans would fit.

**Initial totals** — Standards had three documented findings and five
judgments, with direct submission blocking. Spec had six findings, with
high severity for final performance checks, interruption recovery and
failed reservation handling.

## Follow-up at `6337f890`

Both reviewers rechecked their original findings against
`git diff d9301373...6337f890`. They found the direct booking path
locked and the recovery changes effective for offline operation. The
spec reviewer withdrew the objection to releasing old weights after
checking the retention requirement. The standards reviewer noted two
remaining implementation details. Handoff still distinguished campaign
packets in two places, and the progress reader still reached through the
trainer to the optimizer. Handoff now uses the same paired markers as
the worker. The single optimizer read stays in place to report the rate
actually applied to the update, including damping.

Both reviewers found one new high-severity issue. Standalone completion
verified the last measured segment but inherited its starting counts from
the packet. Removing the first audit from a four-segment fixture still
produced a completed record. Moving one graph fit to the additional-draw
count also passed when the overall sum matched.

The operator now checks a sequence of evidence files. Each successful
reservation names the preceding audit by SHA-256. Each audit identifies
its reservation, worker result and checkpoint. The verifier starts at
zero and reconciles every measured segment, its active performance, its
saved CPU decision and the next parent. It counts only the successful
attempt for each segment. The budget still includes every interruption.
Before writing a completion record the verifier additionally replays all
previous traces against the committed stage journals, checks both earlier
stage exits, and audits the last segment in the usual way. The completion
record contains the segment count and last audit digest.

[Adversarial tests](../../../tests/generation/test_pretrain_history.py)
exercise the missing first audit, changed return, altered raw trace,
missing approval, incorrect parents, rebalanced counts, wrong prior
digest, failed wait gate, and a plausible rehashed performance report.
The positive case follows the digest chain back to the initial
reservation. These tests substitute the expensive learner and its
checkpoint I/O. They do not execute a main training campaign.

## Checkpoint retention and review history

On reinspection of `fbfef339`, both reviewers confirmed the audit and
count fix. One found that an empty earlier partial review could still
pass if the same empty result appeared in both the receipt and its
successor's reservation. The fixture now contains five segments, two
each in A and C, so it can also exercise the final stage's partial review.

The verifier now counts due scores starting at each stage's update zero.
It requires both entry scores, one more fast score per 5,000 optimizer
updates and a full score at exit. Each previous partial result must be
the exact opening sequence of the next receipt. The final stage decision
rechecks that sequence against the validated exit. This works even after
the associated old weights have been released. The tests reproduce the
empty result, a missing 5,000-update check and a changed score in otherwise
matching copies. All three are rejected.
