# A100 capacity handoff for #352

**Production HOLD.** Use the [design](capacity.json) to plan the first
matched measurement for [#352](https://github.com/Avistian/r0/issues/352).
No launch is authorized. Revisit it after #35 and #368. The
[previous measurements](../../../../../issue33/production/README.md)
used a different workload. Their 5,615 MiB sampled maximum on an
81,920 MiB device does not establish a safe batch size here.

## Fixed inputs

Compare a smaller microbatch of four with the candidate of eight first.
Use the same 2,016 prepared tasks in recorded order, 614 context and 410
query rows, 826,560 supervised targets. The old calibration dimensions
and precision are fixed in the design. One optimizer update per batch
gives 504 vs 252 updates. Label quality comparisons accordingly.

Start from the full verified ready pair. Its byte size and export time are
in [receipts](receipts.csv). This is the prepared requirement for the
reader, not a minimum for streaming. A complete block of 1,200 proposals
is required before ranking 1,008 deliveries. For streaming, compare
pipelining the next block with cold preparation, cached replay and warm
reuse at the same identities. Compare eight and twelve preparation
workers separately from reader workers. Retain the eight and sixteen
producer controls from #33 for the ready-first scheduling comparison.
Log actual publication times, queue drain, time to first batch, p50/p95/p99
input waits and early composition drift.

## Measurement sequence

1. After separate approval, run compute-only replay first. Use 4, 8, 16,
   32 episodes per microbatch in order with three matched repetitions.
   Start at the median supported shape, then test the widest actual inputs,
   class tails and feature-dependent missingness. Test the separate model
   envelope up to 4,096 context and 4,096 queries and 256 features using
   independently validated stress inputs. Never attribute those shapes
   to this 1,024-row recipe.
2. Count actual scalar calls and grouped tensor dimensions entering
   forward_group. Compare with [shape projections](batches.csv). Ordered
   groups preserve membership. Grouping inside 32 assumes equivalent
   example-weighted accumulation with 8/4/2/1 steps and verified gradients.
   Whole-pair grouping changes membership. Prefetch and accumulation do
   not increase parallel model batch size.
3. Repeat with live supply. Require at least 30 minutes and ten checkpoint
   rotations. Measure CPU RSS, disk high-water, GPU activity and allocated,
   reserved and sampled memory for train, evaluation, checkpoint and restore.
   Verify the exact next IDs, weights, RNG, optimizer and cursor after a
   forced interruption. Reclaim data only at durable boundaries.
4. Reserve 16 GiB on the device. Stop escalation on memory pressure, unstable
   steps, storage refusal, increasing supply deficit, failed recovery or
   two consecutive gains below 5% in supervised targets/s. Extend beyond
   32 only with stable headroom and useful growth.
5. Price every billed CPU, RAM and GPU interval, including setup, rejection,
   idle time and retries. Add storage, transfer, validation, evaluation,
   images and contingency without double counting. Compare all-in cost at
   matched exposure and quality, separate observed from settled charges,
   and defer the final feasible configuration to #352. Neither $1,000
   nor the calibration rates authorize spending.

## Why to measure compatible groups first

Across 16,128 actual predictor views, none of the ordered batches at any
tested size formed one full compatible group. The [learner](../../../../../../../src/r0/modules/model/lib/learner.py)
groups by context length, query length, actual width and task type.
At size eight, 10,929/16,128 tasks (67.8%) would run alone under this
grouping. A ready queue solves a different problem from shape compatibility.

| Nominal size | Ordered groups | Ordered singletons | Largest ordered group | Groups within 32 | Groups across each pair |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 15,278 | 14,441 | 3 | 8,415 | 4,413 |
| 8 | 13,393 | 10,929 | 5 | 7,710 | 2,492 |
| 16 | 10,592 | 6,830 | 7 | 7,706 | 1,569 |
| 32 | 7,706 | 4,092 | 10 | 7,706 | 1,123 |

These are projected call counts, not measured GPU execution. With 32-task
windows, increasing the cap from eight to sixteen removes only four groups.
Test grouping within the update before increasing queue depth. Verify loss
weights, update equivalence and exact recovery of partial groups.
