# Step 0f qualification on one A100

**The input test passed. The compute test failed.** In the [combined
run](https://modal.com/apps/pszar92/r0-367/ap-pItQXK4XDhDw04sK0ETaeU)
the learner spent 0.515 seconds of 962.345 seconds waiting for inputs.
It reached 9.56% of the [A100's dense BF16 peak](https://www.nvidia.com/en-us/data-center/a100/).
Even erasing every exposed copy and input stall would leave utilization
below 9.57%. Training for quality and architecture selection remain separate
decisions. No training campaign started.

## Reproduce the decision

1. Use revision `01bc1be7df33aac0b7446228dc9afb11a6c07a27`. The
   [worker receipt](a100-packets.csv) records the source digest, result
   digest, GPU, software versions and allocation. It was an A100-SXM4-80GB,
   16 physical CPU cores and 32 GiB with hard caps. There was one worker
   container and no retries. The modeled reservation was $1.98683208. The
   worker took 1,143.62 seconds. Billing was not retrieved.
2. Build the two paper-profile models. Warm each with two updates. Profile
   real forward, backward and optimizer dispatch. Require FlashAttention
   for SDPA, compiled forward and backward in the repeated row blocks,
   and fused AdamW. These checks [raise on missing operators](../../../scripts/graph_supply/step_training.py).
   Other blocks stay eager. The two specializations share the device and
   have independent weights and optimizer clocks.
3. Save both warm states. Time actual updates on nine already-resident
   input shapes in order, repeating until the 120-second floor. Count
   any additional compilation against time. [All 24 steps](gate-steps.csv)
   on 1,218 tables took [120.94 seconds](gate-synthetic.csv), for
   9.40% MFU and 70.68 GiB peak allocation. There were no OOM retries.
4. Reload both warm states and verify weights, optimizer state and moving
   statistics against their digests. Both states changed during the sweep
   and [both were restored exactly](gate-recovery.csv) before live work.
   The temporary files totaled 674,244,238 bytes. This checks serialization
   and restoration on the same host. It cannot certify recovery after a
   host change.
5. For each stage, reset AdamW and numerical monitors. Keep the two models.
   Generate real synthetic tasks, pack into pinned buffers, transfer on a
   separate CUDA stream and train. Record cold prefill separately. Flush
   partial gradient windows on each specialist. A stage must finish its
   entire inventory. Measure elapsed time from the first request after
   prefill through the last synchronized update.
6. Reconcile all [per-stage records](gate-live.csv) and [totals](gate-summary.csv).
   Require at least 900 seconds of live measurement, every stage below 5%
   exposed wait, no peak above 72 GiB and at least 30% MFU. Apply the 30%
   floor to the synthetic interval separately. Neither interval passed
   compute. The [auditor](../../../scripts/graph_supply_audit/gate.py)
   also checks that the intervals fit inside the worker lifetime.

| Stage, width 512 | Tables | Optimizer updates | Measured seconds | Tables/s | Peak GiB | Wait | MFU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A · 4,096 | 400 | 26 | 236.78 | 1.689 | 67.24 | 0.030% | 8.46% |
| B · 25,000 | 78 | 11 | 362.54 | 0.215 | 68.34 | 0.037% | 8.51% |
| C · 60,000 | 30 | 4 | 363.02 | 0.083 | 68.03 | 0.085% | 11.32% |

These 508 inputs comprised 396 fresh graph fits, 86 additional disjoint
draws and 26 Equal-weight tables. Of 1,002 completed proposals, 488
were refused and six more were accepted but unused. The timing includes
their work. There were zero timed-out or memory-limited proposals.
Classification and regression received 342 and 166 tables respectively.
Loss and gradient logs are health signals at this scale. They cannot
establish accuracy or useful learning.

## Does a larger batch help?

[The original live measurement](feeder.csv) used one 4k table at a time
and occupied 40.18 GiB. Checkpointing just the first induced column block
allowed two, moving from 1.570 to 1.689 tables/s, about 7.6% faster. The
host, worker count and exact admissions can differ. The same-host
[interleaved comparisons](queries.csv) provide a second check. Reusing the
inducing queries and trimming unnecessary final receivers helped some
smaller cases but did little for wide ones. That optional path was left
off. Reordering work or switching the dataset to a tall, narrow shape
changes the measured workload.

The table below gives the **last timed occurrence** of each shape, useful
for sizing. The aggregate above includes the slower early steps.

| Rows | Features | Tables per batch | Checkpointing | Peak GiB | Step MFU |
| ---: | ---: | ---: | --- | ---: | ---: |
| 257 | 19 | 333 | None | 70.68 | 8.37% |
| 1,024 | 64 | 43 | None | 70.25 | 9.36% |
| 1,531 | 117 | 18 | None | 70.68 | 9.49% |
| 4,096 | 256 | 4 | First induced block | 69.25 | 8.48% |
| 4,096 | 512 | 2 | First induced block | 67.63 | 8.45% |
| 10,240 | 512 | 2 | Tiled recomputation | 68.82 | 7.29% |
| 25,000 | 512 | 2 | Tiled recomputation | 68.57 | 8.50% |
| 60,000 | 512 | 2 | Tiled recomputation | 67.99 | 11.33% |
| 52,717 | 11 | 2 | None | 53.67 | 36.28% |

The final shape is an explicit exception to the 65–72 GiB sizing goal.
Another whole table at this size exceeds the fitted safe envelope.
Never extend a sequence, repeat a row or count unused activation work
to raise a score. The fixed diagnostic at 10,240 rows is not a fourth
training stage.

## Why the high memory use does not deliver 30%

The model does repeated attention within each column, across features in
every row and across all context examples. Its many 16-dimensional heads
and the intermediate row-by-feature tensors are costly even at full
memory occupancy. In a separate [CUDA event experiment](sdpa.csv),
the measured Flash forward and backward kernels for a 4,096 × 512
classification table took around 236 ms in total. The two full row layers
alone took around 129 ms. The entire table's useful training FLOPs allow
about 167 ms for a 30% score, before accounting for all the projections,
normalizations and optimizer work. This is a timing comparison for those
particular kernels. It does not prove a universal limit for a new kernel.
The measurements survived an [aborted wider compilation test](rejected.csv).
No failed run enters the throughput estimate.

[The original Step 0f record](step0f.md) explains the shape model and
paced feeder tests. [The live variable runs](variable.csv) use the
same clock definitions. The historic raw counters and adjusted counters
are both retained. A length projection runs once per tile in columns and
once per batch in the ICL stack. The [batched counter](../../../scripts/graph_supply/demand.py)
accounts for this. Only useful forward matrix multiplies times three earn
credit, including for tiled training. Rematerialization, idle work, extra
proposals and warmup do not increase the numerator.

## Training-stream timing on the next run

The stored A100 trials reported synchronized elapsed time and exposed
wait. They did not record two CUDA events per training step. Their
training-stream span fraction is **unmeasured**. Subtracting the input
fraction from 100% cannot recover it.

[New instrumentation](../../../scripts/graph_supply/step_training.py)
records an event on the training stream before the model update and
another after the update has been submitted. It reads milliseconds only
after the pre-existing synchronization. Live runs retain the training
stream barrier. The resident sweep retains its device-wide barrier.
CPU checks omit CUDA fields. The [clock audit](../../../scripts/graph_supply_audit/clocks.py)
sums these intervals in seconds and divides by total elapsed time,
including exposed wait. It rejects missing events in a marked series,
invalid durations and spans longer than the corresponding wall interval.
The 90% comparison is a separate activity proxy. A gap in CPU dispatch
can also occur between the two markers, so even a high fraction would
not prove high tensor-core utilization. Local clock tests used simulated
events. The new path has not run on an A100.

## Where another 20 percentage points would come from

For each [full-width interval](gate-live.csv), divide the timed seconds by
the number of delivered tables. At fixed useful work, multiply that time
by the measured MFU divided by the target MFU to get the time allowance.
This includes the amortized cost of the optimizer and input stalls.

| Shape | Measured ms per table | Allowance at 30% | Allowance at 50% | Speedup needed for 30% |
| --- | ---: | ---: | ---: | ---: |
| 4,096 × 512 | 591.95 | 166.95 | 100.17 | 3.55× |
| 25,000 × 512 | 4,648.00 | 1,318.26 | 790.96 | 3.53× |
| 60,000 × 512 | 12,100.63 | 4,563.98 | 2,738.39 | 2.65× |

The [isolated 4k test](sdpa.csv) also gives an order for kernel work.
With eight heads, the useful training FLOPs in the two attention matrix
products equal `12 × 8 × groups × queries × keys × head_width × calls`.
Here 12 counts two multiply-add products in the forward pass and twice
that work in the backward pass. Divide by the measured duration for
the useful attention throughput. The softmax, memory traffic and
rematerialization earn no FLOPs in that calculation.

| Attention operation | Head width | Total ms | Useful TFLOP/s | Share of dense BF16 peak |
| --- | ---: | ---: | ---: | ---: |
| Column summaries | 16 | 33.11 | 28.0 | 8.98% |
| Column broadcast | 16 | 49.53 | 25.0 | 8.00% |
| Two full row layers | 16 | 128.79 | 26.0 | 8.34% |
| Row pooling | 16 | 16.61 | 0.78 | 0.25% |
| Context attention | 64 | 7.65 | 121.3 | 38.89% |

These calls were timed separately from the live end-to-end loop.
Their sum offers a diagnostic comparison across two experiments. Pooling is least efficient but the two full row layers are the
largest time expense. Context attention in this particular small test
already exceeds 30%. Head width co-varies with both sequence lengths
and the number of groups. This does not isolate a causal effect of head
width.

The [separate backend test](attention.csv) favored Flash over cuDNN
and memory-efficient SDPA in the full row layer. The cuDNN pooling
case ran faster, but changing that small part could save only a few
milliseconds if the improvement transferred. A useful next test would
profile forward and backward separately on exactly the same shapes,
then compare a candidate kernel for the full row and column calls.
Verify predictions, gradients and optimizer state on the same recorded
batches. Only a new end-to-end live run can establish an MFU gain.

## Check the limits in the variable-size schedule

The [optional measured policy](../../../scripts/graph_supply/measured_batches.py)
applies first-block activation checkpointing for a full microbatch of
four at 4,096 × 256 or two at 4,096 × 512. The policy checks **both**
dimensions and the number of examples in the batch. Smaller final groups
use the ordinary plan. Each full microbatch needs exactly 16 MiB for
FP32 features. Int64 labels add another 128 KiB or 64 KiB respectively.
Stage A uses 17 MiB host staging pages under this policy. The 96 pages
can occupy 1.594 GiB of shared memory. This storage is separate from
the measured GPU peaks and the resident host data in each worker.

I expanded all 50M scheduled positions with the new batching policy
and the [long-stage class quotas](balance.md). The [training
inventory](training-schedule.csv) has the following estimates.

| Stage | Tables | Largest host page used | Estimated below 65 GiB | Estimated over 72 GiB |
| --- | ---: | ---: | ---: | ---: |
| A | 49,057,200 | 15,003,144 B | 584,736 | 0 |
| B | 822,400 | 99,528,528 B | 144,074 | 0 |
| C | 120,400 | 236,629,952 B | 37,677 | 0 |

Counts represent tables in batches, including short tails. Underfilled
batches account for 1.53% of all positions and 31.3% in Stage C. Zero
estimated overshoots does not guarantee every batch fits an A100.
None of the exact calibrated first-block groups occurred in this plan.
The batch policy therefore earns **no training speed credit**. Forcing
those shapes into training would alter the planned size distribution.

The [policy comparison](plan-comparison.csv) recomputes the role hashes
and compares each window with the base and [balanced
inventory](balanced-schedule.csv). The [verification script](compare_plans.py)
stops on any difference in a planned workload field, including the number
of cells, groups and useful operations. These hashes cover planned work.
They cannot attest to an actual table, gradient or settled cost.
