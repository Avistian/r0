# Bounded observed-task near-duplicate audit

`generation.near_duplicate_report(tasks, atol=1e-8, rtol=1e-5)` compares a supplied
finite pilot without changing tasks, selecting replacements or filtering output.
It is a separate offline diagnostic from the disk-backed exact-content index.
Query targets participate in this audit; its result is not a training feature or
permission to select datasets using downstream evaluation labels.

Continuous inputs and regression targets match when every corresponding cell
satisfies `abs(a-b) <= atol + rtol*max(abs(a), abs(b))`. Tolerances are explicit
r0 diagnostic choices, not source-paper recipes or learned quality thresholds.
Count, ordinal, binary and categorical input codes and classification targets
must match exactly. Classes, schema, shape, dtypes, ordered support/query indices
and missing masks must agree before numerical comparison. Row and column order
matter. Matched NaNs are permitted only for declared missing inputs; other
nonfinite observations are rejected. Scores, probabilities and privileged
mechanism records are excluded.

The report distinguishes all candidate pairs, compatible pairs, matched pairs,
exact-content matches and tasks with at least one matching neighbor. It retains
input-order indices and exact content signatures for attribution. Matching is
not transitive: A may match B and B match C without A matching C. Therefore the
report deliberately does not turn matches into equivalence classes. Different
mechanisms may produce identical finite observations; mechanism equivalence
remains `NOT_MEASURED`.

```python
from r0.modules import generation as g

# Use completed, receipted archives from a declared pilot.
tasks = (task for archive in archive_paths for task in g.load_group(archive))
report = g.near_duplicate_report(tasks, atol=1e-8, rtol=1e-5, max_tasks=256)
```

This is an all-pairs pilot audit, with quadratic runtime. It defaults to 256 tasks
and a 64 MiB numeric working estimate; max_tasks can be explicitly raised to 1024.
Limits reject oversized input rather than silently truncating it. Numeric copies
and conservative temporary-array space are admitted before copying each task.
The byte estimate excludes caller-owned task objects, provenance, Python report
objects and archive decoding buffers; it is not a measured peak-RSS guarantee.
Choose an explicit representative pilot before invoking it on a large campaign.
It is not a 100M all-pairs implementation or a similarity search over mechanisms.

## Checks and pilot boundary

Public tests use literal tolerance boundaries, a nontransitive three-task example,
identity-independent repeats, changed splits, discrete codes, missing masks,
classification labels, opposite finite extremes and hard admission failures.
The initial fixture incorrectly used different random splits for its distance
example; the auditor correctly refused compatibility. The fixture now holds the
split fixed. Original failures remain in ignored evidence.

A retained audit of the frequency campaign's 256 committed tasks examined 32,640
candidate pairs at atol=1e-8 and rtol=1e-5. **Zero pairs were compatible** under the
strict episode contract, so zero matches is not evidence that the pilot is free
of approximate observational or functional duplicates. The earlier exact-content
index remains a separate result. A broader row/schema alignment or functional
comparison requires its own explicit semantics and qualification. No task was
filtered. Evidence and archive hashes are under gitignored
`docs/evidence/issue-30-near-duplicates/`.
