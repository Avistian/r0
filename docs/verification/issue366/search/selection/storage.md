# How long until the first usable inventory?

[Timing and sizes](storage.json) · [Inventory verification](inventory.json) ·
[Recipe](best.json) · [Confirmation](README.md)

Eight local CPU workers took **83.43 seconds** to make 1,008 selected
episodes available. The selector needs a complete inventory. An eight-item
queue cannot start after just eight draws. Allow this startup time in the
next comparison of pre-generation and live delivery.

| Measurement | Result |
|---|---:|
| Proposed / accepted / selected | 2,400 / 2,305 / 1,008 |
| Generation, filtering, write and verification | 83.21 s |
| Including sorting and selection | 83.43 s |
| Selected episodes per wall second | 12.08 |
| Available query targets per wall second | 4,953 |
| Upstream raw files | 303,391,927 bytes |
| All accepted compact files | 668,162,667 bytes |
| Selected compact subset | 280,952,134 bytes |
| Three warm reads of the selected subset | 1.104 / 1.039 / 1.080 s |

The selected files are part of the accepted payload. Do not count
them twice. The measured payload excludes filesystem overhead, ledgers,
checkpoints and raw files from the earlier validation work. The local
audit keeps the 387,210,533 bytes of unselected compact files for
inspection. No cleanup or cold-start speed claim follows.

| Queue length | First payload, bytes | Largest contiguous payload, bytes |
|---:|---:|---:|
| 8 | 2,663,107 | 3,356,220 |
| 16 | 5,407,369 | 6,279,667 |
| 32 | 10,376,636 | 11,201,284 |
| 64 | 18,978,371 | 20,931,433 |

The measurement starts after checking the upstream archive and reading
the frozen comparison schedule. It includes worker startup, regeneration
of the upstream inputs, raw writes and reads, target generation,
ExtraTrees filtering, context features, identity checks, accepted compact
writes and scalar round trips, trace writes, sorting and selection.
The expensive diagnostic probes run separately. All 2,305 accepted
files were subsequently verified against the trace. All 1,008 selected
IDs matched the frozen delivery in order.

At this shape the inventory contains 413,280 query targets. For a target
budget T, preparing complete inventories requires ceil(T / 413280)
inventories if each target is used once. At the observed mean size,
one million available targets correspond to 0.633 GiB of selected
payload before rounding up to complete inventories. Three full inventories
would take about 250 seconds serially at this single observed rate.
These are planning estimates. A single local run does not establish
steady-state throughput, actual GPU consumption, recovery or billing.
Recheck on the selected workload with measured CPU and GPU rates.

After the [inventory comparison](run.md), use a fresh storage path and
the same upstream Python environment.

```bash
python "$S/diversity_storage.py" "$UP" "$Q" "$Q/storage"
python "$S/diversity_inventory.py" "$Q" "$Q/storage"
```
