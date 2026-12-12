# How much compact space does the fallback use?

[Timing receipt](storage.json) · [Inventory audit](audit.json) ·
[Recipe and capacity design](../robust/capacity.json) · [Reproduction](run.md)

Panel 36740 requested 1,200 draws from the seven-family fallback.
Reconstructing inputs from an existing raw bank with eight local workers
produced **1,148 compact episodes in 30.11 seconds**. The other 52
were filtered and retained in the trace. All accepted episodes survived
a scalar encode/decode equality check. The inventory audit verified
the file sizes, hashes, task IDs and availability timeline. It rejected
a copy of the trace with its last record removed.

| Ready episodes | Elapsed seconds | Initial payload bytes | Largest contiguous window, bytes |
|---:|---:|---:|---:|
| 8 | 0.560 | 1,848,942 | 3,811,271 |
| 16 | 0.689 | 4,181,257 | 6,164,467 |
| 32 | 0.928 | 8,151,712 | 10,804,194 |
| 64 | 1.451 | 18,766,283 | 20,141,914 |

The largest single file was 627,496 bytes. The entire inventory took
333,090,765 bytes (0.310 GiB), or 290,148.75 bytes per delivered task.
At 410 queries per episode, 470,680 available query targets imply
0.659 GiB per million targets **at this observed mix and shape**.
Window sizes vary with completion order. They are measurements from a
single run, not worst-case admission limits.

Three sequential reads of the full inventory with the columnar decoder
took 1.476, 1.910 and 1.439 seconds. Files had just been written and
verified. These are warm local reads. All three returned the same IDs in
recorded completion order. The CPU was shared with other synthetic work.

The timer starts before pool creation and ends after the final verified
worker returns. It includes local raw reads, response generation,
filtering, conversion to episodes, compact writes, checksums and scalar
readback. It excludes upstream graph generation, initial manifest
validation, the subsequent whole-folder audit and learner work.
Ready counts reflect verified worker returns. No batch was consumed.

Only compact files count toward the reported bytes. Include
raw storage, staging, queues, checkpoints and metadata when sizing
a real run. The writer reserves up to 1 MiB per file for this bounded
experiment. Actual production admission must account for concurrent
reservations. These figures do not determine the minimum prefill, a
cache break-even reuse count or end-to-end A100 throughput. Retain the
[separate measured calibration and follow-up protocol](../weighted/production.md).
