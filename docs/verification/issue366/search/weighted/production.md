# What to test before a production decision

[Proposed settings](capacity.json) · [Measured calibration and costs](https://github.com/Avistian/r0/pull/370) · [Decision owner #352](https://github.com/Avistian/r0/issues/352)

These settings describe an experiment. They are not a launch packet. They
combine the frozen fallback with the earlier calibration model and untested
queue targets. No paid work is authorized. The original run used a different
mixture and shape schedule. A candidate adapter, bounded storage admission and
a signed budget still need verification.

## Calibration estimate

At batch four the sampled peak was 5,615 MiB of 81,920 MiB. Scaling the
whole peak linearly at identical shapes gives an illustrative 10.97, 21.93
and 43.87 GiB at 8, 16 and 32. This is a one-point scenario, with unknown
fixed overhead, workspace jumps, fragmentation and attention costs. It is
neither a memory bound nor a prediction for another model or context.
Median sampled GPU activity was 100% in the rolling windows. Use supervised
query targets/s and cost at matched quality to choose capacity.

At eight workers the old trace supplied 0.955/s against compact demand
of 1.094/s. If these rates persisted, a 14-task head start would last
about 101 seconds. At 16 workers active supply reached 1.444/s. For
the selected mix, 0.660 local worker seconds per delivered task implies
an idealized 12.1/s at eight perfectly parallel workers, excluding transport,
probes and contention. This CPU figure cannot be paired directly with the
old GPU trace. Remeasure both clocks together.

## Staged test after authorization

1. Replay identical accepted task IDs from a precomputed bank. Compare
   4, 8, 16 and 32 datasets per update in order. Use the same task count
   divisible by 32, three repeats, fixed seed lists and matched exposure.
   Track optimizer steps separately. Only compare at effective batch 32
   with 8/4/2/1 accumulation after verifying gradient equivalence and
   accumulation support. The current trainer steps once per batch.
2. First test 1,024 rows, context 614 and widths 8/16/32/64 by task.
   Exercise long contexts separately with the earlier 4,096-row workload
   and the largest supported configuration. Treat shorter contexts, widths
   128/256 and multi-class tails as separate trials requiring generator
   support. Log group sizes entering forward_group. Grouping by actual
   context, query count, active width and task can split a nominal batch.
3. Start with eight ready-first producers, then sixteen. Include ordered
   control, compact replay, streaming, cold and warm cache with identical
   reuse schedules. At batch four try 8/12/16/20 prefilled tasks where
   storage permits. For larger batches test at least two batches when
   admissible. Check worst-case bytes for reservations, metadata and
   uncommitted tasks before enabling each case. Skip inadmissible cases.
   Do not expand a storage cap implicitly.
4. Record cold start and warmup separately. Require at least 30 minutes
   and ten checkpoint rotations per sustained candidate. Track queue trend,
   publications/s, p50/p95/p99 stalls, CPU RSS, disk high-water mark, native
   GPU allocated/reserved and sampled device memory including eval and
   checkpoint peaks. Force a graceful stop during an active draw, restore
   with a different worker count, and verify identical IDs and state,
   durable reclamation and failure on ambiguous interrupted draws.
5. Proposed stop rules reserve 20% VRAM (16 GiB). Stop escalation on memory
   pressure, nonfinite updates, failed recovery, storage exhaustion, growing
   supply deficit or two consecutive throughput gains below 5%. Extend past
   32 only with stable headroom and useful growth. Price preparation,
   allocation, idle time, retries, transfer, storage and image costs. Report
   observed and settled charges separately. Repeat after #35 and #368.
