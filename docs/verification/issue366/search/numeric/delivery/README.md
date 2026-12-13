# Candidate 6 prepared delivery and interruption

**Source replay passed. Learner recovery and production throughput remain unmeasured.**
The delivery reader consumed 2,016 distinct prepared tasks in the same order
with and without an abrupt exit. Its acknowledged cursor represents 826,560
query targets. No optimizer applied them.

| Inventory | Attempts | Verified accepted | Delivered | Selected bytes | Ready seconds, 8 workers |
|---|---:|---:|---:|---:|---:|
| [37110](37110/storage.json) | 2,400 | [2,296](37110/inventory.json) | 1,008 | 273,200,008 | 89.12 |
| [37130](37130/storage.json) | 2,400 | [2,306](37130/inventory.json) | 1,008 | 283,073,854 | 95.77 |

The [published directory](published.json) used 556,721,046 logical bytes,
including the schedule, under the 600 MiB limit. This limit covers the
ready directory only. Raw inputs, rejected proposals, staging files, logs
and filesystem overhead are additional. Discardable bytes in the inventory
reports are accounting estimates. This experiment retained the originals.

The [reader](restart.json) fetched eight tasks at a time. The uninterrupted
run used one worker with four batches prefetched. A separate process exited
with code 73 after saving the acknowledged cursor at 1,000 with eight pending.
Two workers resumed with 16 batches prefetched. The first unacknowledged
batch replayed, including the boundary between the two inventories.
Peak queued plus pending counts were 32 and 128 respectively.
The research schedule implements the reader interface locally. The run did
not exercise production request admission, pruning or GPU training.

## How much search did this grid need?

The [completed development search](../README.md) contains 2,202 distinct
policies. Nine met the synthetic coverage floors. For a uniform sample of
m distinct policies from this fixed set, the probability of missing all k
qualifying policies is C(2202−k,m) / C(2202,m). The [first sample size](proximity.csv)
with a 95% chance of reaching the best margin within 0.1 percentage points
is 1,710. For any passing policy, 623 sufficed. At 1,000 draws the
[expected shortfall](budget.csv) was 0.0775 percentage points.

The calculation conditions on the entire grid, including its refinement.
It cannot estimate the benefit of new response laws or transfer to new
inventories. The nine finalists shared the same two validation inventories.
Reserve new inventories for any claim about a fixed winner.

## Replay

Complete the [numeric replay](../run.md) first. Use the same offline
environment, source pin, W, S and UP. Use a fresh output directory.

```bash
set -eu
Z=$(mktemp -d)
python "$S/numeric_budget.py" "$W"
python "$S/numeric_storage.py" "$UP" "$W" "$Z"
python "$S/numeric_delivery.py" "$W" "$Z"
python "$S/numeric_restart.py" "$W" "$Z"
cat "$Z/published.json" "$Z/restart.json"
```

Compare ordered identities, file counts, cursor and query counts. Timings
and event hashes may vary. Each storage report records consumption before
the separate reader replay.
