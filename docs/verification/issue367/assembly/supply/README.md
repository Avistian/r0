# CPU supply for the mixed-width probe

The speed check at three tables/s and the proposed MFU thresholds answer
different questions. At three tables/s each full S1 schedule would be
below 1% MFU under the pilot accounting convention. Keep the two checks
separate. Only a qualified operator run can measure A100 performance.

## Width coverage matters for qualification

**The first 800 scheduled tables never exceed 64 active features in any
S1 arm.** A successful four-table, 200-update probe cannot qualify the
widest History tasks. In History the first width above 256 occurs at
zero-based slot 914, and the first 512 occurs at slot 925. The full
schedule has 150 above 256, including 34 at 512. The 1,600-table History
prefix includes 15 above 256 and three at 512. Changing batch size also
changes peak memory and is not a matched replacement for batch four.
The other full schedules reach at most 64 or 96 features.

The completed measurement and final log include `max_active`,
`above_256` and `at_512` for exactly the scheduled slots in the run.
Keep activation checkpointing on without a representative memory test.
Avoid projecting the narrow probe's peak allocation to 512 columns.
The optional batch-eight diagnostic requires separate operator review
of memory and budget. Keep the four-table probe as the pricing input.

## Model arithmetic

Use the first 800 scheduled tasks for a 200-update probe at batch four.
The [work estimates](estimates.json) also include the first 1,600 for
batch eight and all four screening checkpoints at batch four. The
calculation uses each task's actual active width and classification or
regression head. For mean forward cost F FLOPs and throughput R tables/s,
the pilot reports MFU = 3 × F × R / (312 × 10¹²). Invert that equation
for each target. The estimate excludes elementwise and recomputation
overhead and does not model actual device execution. No GPU was used.

| Arm | Probe forward GFLOP/table | Probe tables/s at 30% | Full S1 tables/s at 30% | Full S1 tables/s at 50% | Full S1 MFU at 3 tables/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 281.53 | 110.8 | 110.8 | 184.6 | 0.813% |
| equal-weight | 281.78 | 110.7 | 111.3 | 185.5 | 0.809% |
| history | 280.75 | 111.1 | 99.2 | 165.4 | 0.907% |
| revised-split | 280.59 | 111.2 | 110.7 | 184.5 | 0.813% |
| nine-wide | 280.84 | 111.1 | 110.7 | 184.4 | 0.813% |

## Local CPU measurements

The [raw records](reader.jsonl) cover three passes per arm and mode on
one shared CPU host. Each opens the complete schedule independently.
Both modes use two reader threads, prefetch two batches, consumption
events, the same prefix of 200 four-table batches, and acknowledgements.
The read mode validates the delivered IDs and splits. The pack mode
also fits the context-only CPU transforms and checks every output shape.
Each pass begins with a fresh source. The OS page cache is uncontrolled.
Arm order rotates and the first mode alternates. Report medians. These
are single-host results with concurrent jobs, not production limits.

| Arm | Open seconds, six passes | Read tables/s | Read and pack tables/s | Packing and checks ms/table | Reader wait in pack pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| native | 45.31 | 238.9 | 63.3 | 15.04 | 2.9% |
| equal-weight | 31.19 | 215.2 | 64.9 | 14.83 | 2.5% |
| history | 54.73 | 230.3 | 63.1 | 14.48 | 7.4% |
| revised-split | 46.14 | 234.3 | 65.5 | 14.64 | 2.7% |
| nine-wide | 46.56 | 271.5 | 64.5 | 14.25 | 6.7% |

Reading alone exceeded the modeled probe demand for 30% MFU in every
arm. Adding CPU packing brought every median below that rate. On this
host the pack step alone took more than the roughly 9 ms/table available
at that target. Measure the actual worker before choosing CPU capacity.
A reader-only speed test misses the cost of the context transforms.
Source verification added 31–55 seconds at the median across arms.

Throughput excludes opening and shutdown. Opening checks all file
hashes for both modes. The reader overlaps upcoming work with packing.
The waiting fraction here has no learner in its denominator. It cannot
establish the proposed learner-wait gate. Reading plus packing excludes
optimizer work, host-to-device copies, device execution and checkpoints.
It is an optimistic throughput comparison for this particular CPU host.
A different CPU, file cache or storage mount can change it substantially.

The original 10,000-task audit was a different run and used the full
schedule. The pilot precomputes the entire inventory before training.
Online generator capacity therefore does not determine the rate at
which the worker can verify, read and pack it.

## Repeat from retained pools

From the repository root set ROOT to the directory containing the five
arm folders with `pool/published.json`, `pool/selection.jsonl` and
`pool/ready/`. OUT must be a new directory. This reads each complete
pool six times and writes local event logs. It never trains a learner.

```bash
D=docs/verification/issue367/assembly/supply
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" \
PYTHONPATH=src python scripts/mixture367/profile_supply.py "$ROOT" \
    --pins "$D/pins.json" --out "$OUT"
```

[The replay script](../../../../../scripts/mixture367/profile_supply.py)
reads the [ordered pins](pins.json) and emits per-arm model estimates
and trial timings. Compare `prefixes` with that arm in estimates.json.
Timings and event hashes differ between runs. The retained trials used
the same two measurement paths in a local driver before extraction into
the replay CLI. The replay implementation was separately exercised on
both modes. There is no live performance, spending or launch approval.
