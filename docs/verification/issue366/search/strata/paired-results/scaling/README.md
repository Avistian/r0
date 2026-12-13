# CPU preparation for the revised split

On this 12-logical-CPU host, use 12 workers for the fastest observed
aggregate preparation and eight for lower memory. Twelve won four of six
matched timings. The first pass favored eight (21.23 vs 20.75 tables/s).
The alternating repeat favored twelve (21.98 vs 16.89). Host load varied.
These results do not settle production concurrency.

| Workers | Runs | Deliveries/s | Range | Maximum sampled tree PSS, GiB |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 3.44 | 3.36–3.52 | 0.947 |
| 2 | 3 | 7.50 | 7.37–7.63 | 0.832 |
| 4 | 3 | 13.63 | 12.73–14.22 | 1.142 |
| 8 | 6 | 18.81 | 15.31–21.83 | 1.821 |
| 12 | 6 | 21.35 | 17.01–29.98 | 2.484 |

Rates divide all deliveries by summed wall time. Every run regenerated
1,200 sources and reproduced all 1,008 selections, including exact
agreement on which other proposals were rejected or left unused.
Compare delivery hashes within blocks 48–50 across the [initial runs](paired-scale.csv),
[12-worker extension](paired-scale12.csv) and [repeat](paired-repeat.csv).
These are the same three inventories throughout.

Each run starts a new process. Timers begin before source setup and end
after writing the delivery CSV. They cover raw disk spooling, 48 serial
supplemental observations, context routing, remaining observations,
filtering, fit input loading and ranking. They exclude interpreter
startup, subsequent verification, training shard export and learning.
The process pool waits for each stage to finish. Filesystem caches were
not flushed. No GPU or sustained streaming rate was measured here.

The monitor samples proportional resident memory across the child tree
about once per second, including post-timing verification. It can miss
brief peaks. Initial samples used installed psutil 7.2.2. The extension
and repeat read Linux smaps_rollup directly as does the checked-in
monitor. Separate peak RSS fields describe the parent and largest child.

After [paired replay](../../paired.md), set UPSTREAM to the existing
pinned source checkout and use fresh output directories.

```bash
lock=037d2309a974b92a810a258d5e4b4c46df8db234703420ec949902845d6522c4
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python "$S/bulk_scale.py" "$lock" "$UPSTREAM" "$O" "$W" "$O/paired-scale"
python "$S/bulk_scale.py" "$lock" "$UPSTREAM" "$O" "$W" "$O/paired-scale12" --saturation 12
python "$S/bulk_scale.py" "$lock" "$UPSTREAM" "$O" "$W" "$O/paired-repeat" --repeat
```

## Full source replay

The [complete replay](replay-split-all.csv) uses the 12-worker extension
for blocks 48–50 plus fresh processes for 51–63. All 19,200 raw hashes
matched the retained inventory. The original and regenerated CSV files
were byte-identical in each block. Of 19,126 accepted draws, 16,128
were selected. The other 74 proposals were rejected. These additional
blocks check reproducibility and do not enter the scaling comparison.

```bash
mkdir "$O/paired-replay"
for j in {51..63}
do
  python "$S/bulk_replay.py" "$lock" "$UPSTREAM" "$O" "$W" "$O/paired-replay/$j" "$j" --workers 12
  cmp "$O/paired-replay/$j/delivery.csv" "$O/paired$j/primary-delivery.csv"
done
```

The local archive `r0-366-v5-replay-138dd1d7.zip` contains both
ledgers, per-address source hashes and timing receipts. Its SHA-256 is
`138dd1d7d197e3bacac6d61ba7242ae2f51d0d023778fbbf03d14e8e80b57fe9`.
