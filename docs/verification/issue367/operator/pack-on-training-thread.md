# Where the pilot packs tables

## MEASURED on the original CPU build

[The pilot opens the source](../../../../scripts/mixture367/pilot.py#L59-L69)
with two workers and two batches of prefetch.
[DeliverySource](../../../../src/r0/modules/delivery/lib/source.py#L154-L161)
uses a thread pool for reads. After delivery,
[forward_group](../../../../src/r0/modules/model/lib/batched.py#L81-L88)
calls CPU pack once per view, in order, on the caller's training thread.
Increasing reader concurrency leaves that loop serial.

[Supply measurements](../assembly/supply/README.md#L46-L63) include
packing and shape checks over the first 800 tables. Medians were
15.04 ms for Native, 14.83 for Equal-weight, 14.48 for History and
14.25 for Nine-wide. This shared-host result predates the FP32 packing
change. Repeat the CPU profile after that change before sizing machines.

## MODELED ceiling

At those medians, 1,000 divided by milliseconds per table gives
66.5–70.2 tables/s per packing core. Using the
[native prefix estimate](../assembly/supply/README.md#L29-L44)
of 281.53 GFLOP per forward pass, MFU is approximately
3 × 281.53 × tables/s divided by 312,000. That gives 18.0–19.0%
even under perfect overlap if those timings persist. This estimate
includes validation overhead and excludes other host stalls.
The 30% target would require about 111 tables/s or at least two
ideal packing cores, plus independent reader and trainer resources.
It does not establish a production CPU request.

## PROPOSED options for Piotr

| Option | Change and restart risk | CPU acceptance | NOT MEASURED until A100 |
| --- | --- | --- | --- |
| Worker processes | Pack in N processes into a bounded pinned host buffer pool. Reorder by schedule slot. Acknowledge only consumed batches and discard speculative work at resume. Unordered completion could change gradients. | Force a slow first slot and restart with a full queue. Compare each input tensor, mask, scale, ID, optimizer step and cursor bit for bit with serial packing. | Sweep workers and buffer depth. Measure transfer overlap, pinned RAM, reader wait, tables/s and MFU. |
| FP32 shards | Store context-fitted tensors with a versioned transform hash and ordered manifest. Have the reader verify each shard. Stale transforms or different rounding can invalidate restart. | Compare every tensor, vocabulary, target and restored suffix with fresh serial packing. Reject corrupt shards and mixed versions. | Measure bytes read per table, GPU starvation, peak memory and end-to-end MFU. |
| Current serial packing | Keep existing state and acknowledgement logic. Piotr waived the floor only for #367. The schedule still risks stalls. | Replay the suffix after checkpoint and compare ordered tensors and counters with an uninterrupted pass. | Compare compute-only and training traces. Check contention, wait, throughput and peak memory. |

Low reader wait alongside low MFU suggests a trainer bottleneck.
A device timeline is needed to distinguish packing from transfers,
synchronization and small kernels. No trainer change is included.
