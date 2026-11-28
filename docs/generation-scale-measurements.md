# Measured pilot costs and the 100M target

The V4 workflow can allocate, shard and resume 100M independent source task IDs.
**The current implementation has not demonstrated that volume or an hours-long
runtime.** The local pilot makes a single-Colab, several-hours expectation
unsupported. Coverage and retention are not substitutes for throughput capacity.

## Observed pilot

At source revision `d62b8bb323650428464d529dc91908439003dbc7`, the 196-cell V4
pilot generated two tasks per cell: 392 proposals, 392 committed datasets,
80,256 rows and zero rejected proposals. All archives reopened; exact observed
content signatures were distinct. A per-cell count audit confirmed every quota.
Archive files totalled **234,483,240 bytes**; all per-shard files totalled
**235,329,461 bytes**. These are file lengths, not allocated disk blocks or a
measurement of future filesystem inode overhead.

The complete pilot took 337.67 seconds, including generation, sealing and replay
inspection. It ran locally on aarch64 CPU with one numerical thread while a
separate full verification process was active. Per-cell timings include run
setup, generation and persistence; they exclude final whole-campaign sealing and
replay. This is an in-process pilot under the campaign writer lease. Guarded
subprocess generation/resume was checked separately.

## Linear sensitivity calculation, not a capacity forecast

For each cell, divide its measured archive bytes and elapsed run time by its two
committed tasks, then multiply by its allocation in the V4 100M plan with a
1,000-task floor. Sum over cells. This keeps the actual production mixture weights;
it does not multiply the unweighted pilot average. Rejected-proposal costs would
be included, but this small pilot observed none.

The result is approximately **63.46 TB of archives**, **63.68 TB of per-shard
files**, and **414 single-worker CPU-days**. TB means decimal 10^12 bytes.
The worker estimate is not elapsed cluster time and is not a measured Colab rate.

| Group | Allocated tasks | Linear archive TB | Linear worker-days |
| --- | ---: | ---: | ---: |
| analytic | 11,129,334 | 4.28 | 34.6 |
| causal | 11,101,334 | 0.60 | 12.2 |
| direct-forest | 11,113,334 | 4.01 | 61.5 |
| ensemble | 11,093,333 | 1.58 | 16.4 |
| fitted-tree | 11,097,333 | 27.30 | 49.5 |
| mitra | 11,121,333 | 11.39 | 68.0 |
| network | 11,117,333 | 1.26 | 16.5 |
| structural | 11,121,333 | 12.23 | 142.3 |
| tree | 11,105,333 | 0.82 | 12.9 |

Only two tasks per cell were measured. New seeds, extreme draws, larger groups,
I/O contention, backend variation, additional rejections, parallel efficiency and
long-run validation costs are unmeasured. Larger shards may amortize overhead;
concurrent CPU load also affects the numbers. Do not use these estimates as a
provisioning guarantee or divide by a worker count and call that a proven runtime.

The 10,000-row TabForest regimes account for much of the archive volume. Direct
per-row forests also retain many separate mechanisms. Reducing their allocation
or deleting their provenance would change the requested coverage or replay
contract; neither was done to improve these numbers.

## Before a 100M launch

The same linear calculation puts **23 of 196 cells** above a current time or
archive guard when projected to 128-task shards. The notebook's 100M cell only
writes a plan; its default shard size is not qualified by the two-task pilot.
Do not launch that entire plan unchanged based on this result.

First measure wider seed samples and candidate shard sizes on the intended
hardware, verify the complete save/reopen/resume path, and choose explicit
per-cell limits and shard plans from those results. Qualify storage layout,
parallel execution, and failure/replacement rates. Preserve all agreed source
options and separately identify any deliberate quota changes. Profile generation,
serialization and validation before selecting optimizations; do not assume the
bottleneck is numerical tensor evaluation alone.

Retained per-cell timings, byte counts, allocation-weighted calculations and the
23 projected guard exceedances are in ignored
`docs/evidence/issue-30-direct-campaign/full-portfolio/cost-sensitivity.json`.
No 100M generation, paid compute or hosted Colab benchmark was performed.

A subsequent [lossless archive compression change](generation-archive-compression.md)
reduces new container sizes while preserving every member. The figures above
remain measurements of the original stored archives and source pin; they are not
a revised capacity forecast for compressed production runs.

[Per-cell shard sizes](generation-cell-shards.md) now allow explicit execution
geometry while preserving quotas. Separately, weighting the compressed pilot
archives by the same 100M allocation gives **32.17 TB** of archive bytes. This
is still a two-task-per-cell linear sensitivity estimate, not a capacity forecast;
it does not revise the generation runtime estimate. The calculation is retained
in ignored `docs/evidence/issue-30-archive-compression/compressed-sensitivity.json`.
