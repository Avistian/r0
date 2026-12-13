# Preparation for the Useful allocation

Eight local CPU workers independently regenerated both fresh inventories.
Each inventory delivers 1,008 episodes with 410 query labels each. The
clock starts after the source and frozen schedule are checked. Include
worker startup, upstream generation, filtering, feature extraction, response
routing, compact writes and round trips, sorting and family selection.
Exclude comparison probes and the later audit. Other CPU work overlapped
these runs, so use the figures for planning only.

| Inventory | Ready (s) | Episodes/s | Accepted | Selected MiB | All accepted MiB | Raw MiB | Largest 8-item window MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| [36910](36910/storage.json) | 102.31 | 9.85 | 2,293 | 270.04 | 623.23 | 290.34 | 3.54 |
| [36930](36930/storage.json) | 102.18 | 9.87 | 2,313 | 269.89 | 625.37 | 289.15 | 3.84 |

Verify every identity, accepted and refused outcome, exact delivery order
and payload size against the two audit traces. The [first](36910/inventory.json)
and [second](36930/inventory.json) checks also reconcile all accepted files
and queue payload bounds. Selected bytes are included in accepted bytes.
No pruning occurred during this diagnostic.

A complete pool must be ready before selection. For a budget of T query
labels with single-use episodes, prepare ceil(T / 413280) inventories.
At a measured learner rate of g episodes/s, each ready pool buys 1008/g
seconds for the next one. Sustained operation needs preparation consistently
within that time or a larger upfront inventory.

This measurement excludes model execution, concurrent GPU consumption,
checkpoint rotation, restart, filesystem overhead and billing. The earlier
A100 calibration used another workload. Do not combine its consumption rate
with this CPU timing to claim a production configuration.
