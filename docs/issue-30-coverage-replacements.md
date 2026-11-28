# Explicit replacement rounds for committed-output quotas

Coverage plans allocate proposals. `seal_coverage` and `replacement_coverage`
now support filling failed proposal slots with fresh source tasks **in the same
strata**, without erasing rejections or quietly moving quota to easier families.
This is committed-output accounting, not scientific-quality acceptance or an
unbounded rejection-sampling loop.

## Workflow

Finish/resume the original plan until every proposal has either a verified
archive or a durable rejection. Then explicitly seal that output directory:

```python
from pathlib import Path
from r0.modules import generation as g

root = Path("campaign")
original_out = root / "round-000"
seal = g.seal_coverage(plan, original_out)
replacement = g.replacement_coverage(
    plan,
    original_out,
    max_proposals=1000,
    shard_size=32,
)
if replacement is not None:
    # Execute only the desired bounded window, into a distinct sibling directory.
    result = g.run_coverage_shard(replacement, 0, root / "round-001")
```

`max_proposals` is required. If the deficit exceeds this bound, planning fails
rather than reducing the requested coverage or starting an unlimited loop.
`None` means the sealed round has no missing committed tasks. The function does
not launch generation. Preserve the replacement plan and finish its remaining
shards before sealing that round. Another failed replacement can require another
explicit, separately bounded round.

A plan's `total` remains a proposal count. Across a replacement chain, sum the
committed outputs to measure progress toward the original per-stratum targets;
sum every round's proposals and retained rejections to report the actual cost.
The original 100M target does not imply a 100M-attempt ceiling or automatic
permission to keep trying indefinitely. A replacement round is itself bounded
at 100M proposals by the existing coverage format.

## Identity and allocation

For each stratum, the replacement minimum is exactly `requested - committed`
from the verified terminal report. Leaf weights become zero, so there is no
residual redistribution. Zero-deficit strata remain with zero allocation; this
preserves tags and explicit hierarchy branches. Recipes, sampling/construction
laws, observation controls, seeds and resource bounds are unchanged.

Replacement task IDs start at `parent.start + parent.total`, beyond **all**
parent proposals, including rejected ones. The versioned plan and archives
retain this interval. A `replacement-parent` tag binds every cell to the exact
parent plan identity. Keep each parent plan/output directory to retain the chain.
Planning twice from unchanged inputs produces the same plan; it does not reserve
another interval or launch more work. Coordinate unrelated campaigns' ID ranges
separately. The existing tag limit applies, so an initial plan needs room for the
one lineage dimension.

Only independent-source plans support this operation. Frozen mechanisms are not
made independent by assigning new IDs. Committed outputs remain defined by
archive integrity and request binding; exact/near-duplicate policy, mechanism
coverage and downstream usefulness require their separate audits. Conditioning
on successful generation can change the within-stratum distribution. Rejection
rates and reasons therefore remain part of the dataset provenance even when
committed counts eventually meet every quota.

## Terminal sealing and concurrency

`run_coverage_shard` now holds a campaign-wide shared filesystem lease for the
entire guarded worker execution. Different shards can hold shared leases at the
same time. Sealing requires a nonblocking exclusive lease and refuses any active
campaign writer, pending proposal, admission without an outcome, or incomplete
archive. It also retains the existing per-shard locks and request checks.

The terminal receipt stores the verified report and a streamed SHA-256 digest
of output file paths and contents. Lock files and the seal itself are excluded.
Symbolic links, nonregular files and traversal errors are rejected. Re-sealing
or planning replacements rechecks the report and contents; changing a failure
message without changing counts is still detected. The scan is bounded in
memory but its I/O scales with the retained output size.

After sealing, `run_coverage_shard` refuses generation and retries in that
folder. The old rejection is not converted into success. An interrupted job
with pending tasks must first resume in its original round; it cannot be
replaced as though it were a confirmed rejection. There is no automatic unseal.
Keep new plans, reports and logs outside sealed directories.

This coordinator uses local/mounted filesystem locking. All campaign writers
must use the campaign runner. It is not an object-store transaction or protection
against arbitrary external writes; later verification detects changed content.
Provider durability/flush still needs to follow the normal saved-run procedure.

A completed all-rejected attempt leaves an empty ZIP without a completion
receipt. That artifact is preserved. The inspector distinguishes it from an
interrupted archive only when it is an exact empty ZIP and matching admission
and attempt records prove all admitted IDs failed, with no completed or
uncommitted outputs. Partial or unproved archives still block sealing.

## Evidence and remaining scope

Focused checks cover per-cell deficit arithmetic, fresh intervals, repeated
replacement rounds, zero-count cells, unchanged source controls, JSON reopening,
real guarded execution, sealed retry refusal, simultaneous shared leases,
active-writer/pending rejection, same-count failure-record tampering, symlinks
and all-rejected versus interrupted empty archives. Existing coverage, hierarchy,
reporting and TabForest campaign checks also pass.

A bounded real MLP example retained the known task-221 moment rejection. Of its
two initial proposals (220–221), one committed; a fresh same-cell proposal at 222
committed and filled the two-output target. Both rounds retained their seals and
the original failure. This isolated two-task example is not a claim that the
full V2 portfolio has met its quotas. Evidence is gitignored under
`docs/evidence/issue-30-coverage-replacements/`.

This adds explicit failed-proposal replacement. Quality-based admission, adaptive
or cost-aware mixture weights, rejection-conditioned distribution measurements,
full-scale throughput/storage qualification and final repository verification
remain separate work. It does not disable the finite-moment guard or remove any
source option merely to pass a pilot.

A subsequent full V2 portfolio pilot met all **140 two-task cell quotas** across
two sealed rounds: 281 proposals, 280 committed tasks, one retained rejection.
The replacement used source ID 280, beyond the original 0–279 interval, in the
same MLP cell. All archives reopened; exact observed-content auditing found 280
unique tasks and zero duplicate occurrences, spanning 64,896 rows. The complete
local pilot, sealing, reopening and audit took 127.69 seconds on ARM with one
numerical thread. This full pilot used the in-process runner under the campaign
lease; guarded subprocess execution was checked separately. It is not a 100M
throughput forecast or a downstream-quality result. The source option gaps and
final full repository verification remain open.
