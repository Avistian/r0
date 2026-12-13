# Recorded CPU preparation work on inventories 48–63

History required **2.09 times** the recorded work of either 1,200-draw
policy after including the separate routing pass. It cost more on all
16 inventories, ranging from 1.89 to 2.24 times as much. Each policy
delivered 16,128 tables. The two references per inventory reuse those
deliveries, so each inventory contributes once.

| Policy | Proposed | Accepted | Upstream s | Postprocessing s | Worker s | Tables per worker s | With routing s | Tables per s with routing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Revised split | 19,200 | 19,126 | 7,690.90 | 2,714.76 | 10,405.66 | 1.550 | 11,193.80 | 1.441 |
| Nine-wide | 19,200 | 19,126 | 7,690.90 | 2,714.76 | 10,405.66 | 1.550 | 11,193.80 | 1.441 |
| History | 38,400 | 36,972 | 17,123.27 | 6,225.65 | 23,348.91 | 0.691 | 23,348.91 | 0.691 |

[Per-inventory receipts](costs.csv) use `primary` for the revised
split. Both 1,200-draw policies rank the same proposals and share
their preparation timers. The rows describe alternative policies.
Adding them would double-count shared work.

## What the timers cover

The recorded `worker_s` is the sum of elapsed timers on individual
workers across **all** attempts, including rejections and accepted
tables left out of delivery. The upstream column sums the native
generator records. The remaining time includes reading the cached
inputs, transforming responses, checking acceptance and preparing
accepted episodes. Postprocessing is the difference from the rounded
worker total. Rates divide delivered count by total seconds.

On those timers alone History costs 2.24 times as much. The two
smaller policies also used a separate 788.14 seconds of routing
across the 16 inventories. The last two columns include that measured
pass once per inventory. History includes its signal computation in
its proposal timer, so the separate routing field is blank. The
balanced receipt's full elapsed timer overlaps work already counted
and covers only part of the pipeline.

These sums measure worker occupancy. Concurrent workers overlap in
wall time. A replay reuses retained source timings even when it
recomputes observations. Neither an end-to-end rerun nor a parallel
throughput benchmark was performed here. The timers omit source
archive writes, descriptor extraction, audit model scoring, final
ranking, output serialization, training and GPU costs. No host
throughput, dollar cost or learner advantage follows from these rates.

## Reproduce from retained evidence

Run from the checkout with `O` pointing to the existing overnight
output and a fresh destination.

```bash
python3 scripts/mixture366/history_costs.py "$O" "$O/history-costs.csv"
cmp "$O/history-costs.csv" docs/verification/issue366/search/strata/paired-results/history/costs.csv
```

The script checks completed policies, proposal identities and counts,
family, operation and shape totals, source timing medians and the
balanced routing receipt. It reads the retained native JSON records
under each bank, wide and shape folder. It never loads table arrays.
