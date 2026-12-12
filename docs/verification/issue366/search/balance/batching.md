# How much of a batch can run together?

**Measure compatible group sizes in the next A100 sweep.** A ready queue
can fill quickly and still yield mostly scalar calls. For these inventories,
the unmasked [learner](../../../../../src/r0/modules/model/lib/learner.py)
groups episodes by context length, query length, actual feature count and
task type. Even nominal widths of 8, 16, 32 and 64 generate many active
widths. Grouping by requested width would overestimate available parallelism.

## Eight episodes per microbatch

Read all accepted compact predictor views. Look up the selected identities
in order. Count scalar calls and batched calls together as groups. The last
two columns give lower bounds on calls with separate partial batches per
shape. The 32-example variant keeps update membership fixed, assuming a
32-example effective batch. The inventory-wide variant can change it.
Neither is an observed speedup.

| Inventory | Rule | Selected MiB | Keys | Ordered groups | Singletons | Groups within 32 | Groups across pool |
|---|---|---:|---:|---:|---:|---:|---:|
| 37010 | margin | 266.78 | 69 | 847 | 701 | 492 | 166 |
| 37010 | behavior | 267.43 | 65 | 831 | 677 | 485 | 163 |
| 37010 | native | 264.38 | 67 | 835 | 674 | 491 | 164 |
| 37030 | margin | 269.61 | 67 | 842 | 686 | 475 | 166 |
| 37030 | behavior | 272.91 | 69 | 848 | 703 | 492 | 168 |
| 37030 | native | 273.97 | 69 | 837 | 680 | 475 | 168 |

The [first](37010/batches.csv) and [second](37030/batches.csv) reports
include caps of 4, 8, 16 and 32. The whole inventory contains 1,008 tasks,
so an effective batch of 32 leaves a final partial group of 16. Keep that
tail explicit in any matched comparison.

## What to compare next

1. Replay identical selected IDs in order, then bucket compatible predictor
   views within each optimizer window. For uneven microbatches weight the
   loss by the number of examples and verify the resulting update against
   the same 32-example reference. Keep partial groups in the checkpoint cursor.
2. Run the fixed-shape compute ceiling separately. Track actual group sizes,
   singletons, input wait and processed query targets per second alongside
   allocated, reserved and sampled memory. A larger nominal batch alone
   cannot establish GPU capacity.
3. Compare cold compact reads, warm reads and overlapping preparation while
   preserving task IDs. Include slow draws and checkpoint recovery. Inventory
   selection requires a ready pool before it can choose its 1,008 episodes.
   Exact global quotas conflict with immediate per-episode dispatch.

## Local CPU replay

Each run rebuilt 2,400 proposals, selected 1,008 tasks and verified the
order for all three quota rules. [Run one](37010/storage.json) took
246.30 seconds with 609.96 MiB of accepted data and 289.81 MiB of raw
input. [Run two](37030/storage.json) took 118.18 seconds with 615.87
and 289.69 MiB respectively. All [2,287](37010/inventory.json) and
[2,292](37030/inventory.json) accepted files survived independent replay.
One full pool contains 413,280 supervised targets. Compare its preparation
time with 1,008 divided by the eventual measured learner rate in episodes/s.
The two local rates were 4.09 and 8.53 episodes/s.

The eight local workers shared CPUs with other diagnostics. Timings include
reconstruction, rejection, compact staging and Margin selection. The other
two selections reuse the verified spool. Staging includes the selected bytes.
Raw and compact files coexisted. No data was pruned. These observations
cannot establish a preferred worker count, training throughput, peak VRAM
or total billed cost. Keep those decisions with #352.
