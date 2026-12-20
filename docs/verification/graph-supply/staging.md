# Longer queues without reserving the maximum shape for every slot

The original long-stage runner gives every open microbatch its own
fixed-size memory slot, called a page in the feeder code. It can hold
64 pages at 104 MiB in B or 240 MiB in C. A second 64-page bank of
that size would double the maximum allocation. The planned mix seldom
requires the largest shapes. The [updated runner](../../../scripts/graph_supply/staging.py)
can use **65–128 logical slots** when it knows the complete long-stage
chain and proves the byte limit before starting workers. Ordinary
queues and all Stage A runs keep their original layout.

## Allocation

1. Form the same ordered microbatches, keeping their row counts,
   features, tasks and slot IDs. Assign one unique group ID in the
   chain. Group ID and queue position have different meanings. A group
   has the same ID for its entire life. A queue position may be reused
   by a later group once the learner finishes copying its predecessor.
2. Bound each group's bytes by `batch × rows × (4 × features + 8)`.
   Features are FP32. Every slot allows an int64 target per row, even
   if its actual regression targets fit in float32. Round up to 4 KiB.
3. Reserve one reusable region of size `s` per open position. Give each
   group larger than `s` a private, disjoint region for the lifetime
   of this chain. Include private regions even if the group has yet
   to start. A different completion order cannot raise the allocation.
4. Choose the smallest total over all distinct aligned group sizes
   and zero. Between any two consecutive sizes the private set stays
   fixed and each extra byte increases the common reservation. A sorted
   pass can therefore minimize storage exactly. Zero means all groups
   can have private regions. A short final chain can benefit from this.
5. Reject the chain if the minimum exceeds the original 64-page byte
   limit. A missing chain, invalid shape, unknown group, wrong file
   length or queue outside the supported range also raises an error.
   The reader, worker and supervisor build the same layout. The
   ordinary microbatch capacity and page acknowledgements remain in
   force. No refused table earns training credit.

## Every planned long-stage chain

[The storage exercise](queue_storage.py) reinstates the measured batch
policy and binary quotas, verifies the complete stage inventories and
prepares every chain twice. It independently searches **all** possible
stride breakpoints. It opens the backing file, checks its length and
checks the addresses for every combination of logical position and
group. The original [A100 measurement shapes](staging-control.csv)
are a separate control. The original measured runs used 16 slots.

| Planned stage | Slots | Chains | Groups | Fixed-size reservation | Actual largest file | Original cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [B](b-staging-96.csv) | 96 | 115 | 59,704 | 9.75 GiB | 2.57 GiB | 6.50 GiB |
| [B](b-staging-128.csv) | 128 | 115 | 59,704 | 13.00 GiB | 2.97 GiB | 6.50 GiB |
| [C](c-staging-96.csv) | 96 | 34 | 17,125 | 22.50 GiB | 4.04 GiB | 15.00 GiB |
| [C](c-staging-128.csv) | 128 | 34 | 17,125 | 30.00 GiB | 4.41 GiB | 15.00 GiB |

All [298 file checks](staging-peaks.csv) fit the previous staging caps.
The 942,800 distinct planned positions were checked at two depths.
Counting both depths as training examples would be double counting.
File size bounds the memory mapped for shared training inputs. It does
not measure resident memory or cover private worker state, model
loading, pinned copies, filter scratch space or allocator overhead.

The [original queue simulations](later.md) record unconditional
support for the older fixed-size policy. Their `supported` field
correctly remains false above 64 long-stage positions. For the new
conditional policy, require a passing memory proof for every relevant
chain and check the `wait_pass` field separately. Both checks are
necessary. They cannot establish GPU performance.

## Repeat the storage and delivery checks

Use the [local generation environment](reproduction.md) and
[12-window plan](reproduce-training.md). Generate the two three-worker
tail traces at the original 16 pages first. Use the same seed, real
proposal grants and exact delivery order when changing the queue.

```bash
python -BP "$D/queue_storage.py" "$W/twelve/windows.jsonl" "$W/storage"
for stage in B C
do
    "$PRIOR_PYTHON" -s -BPu -m graph_supply_audit.later --upstream "$UPSTREAM" \
        --layout "$R/layout" --audit "$D" --stage "$stage" --mode tail \
        --workers 3 --pages 128 --repeat "$R/$stage-tail/supply.jsonl.gz" \
        --out "$R/$stage-packed"
done
```

These tail controls use the earlier long-stage minority distribution.
Repeat each against its own source. A fresh run can assign different
overflow addresses when proposal times change. Check each update's
prepared input digest before releasing its page. Then compare every
proposal outcome, including refusals. The aggregate hashes and
proposal counts are meaningful for that paired comparison only.

[Stage B](b-packed-long-match.csv) matched **116 batches and 1,600
tables**, including all 3,673 proposal outcomes and 12 grants. The
[128-slot file](b-packed-long-staging.csv) held 116 dedicated regions
in 1,102,516,224 bytes. The [full run](b-packed-cpu-supply.csv)
sampled up to 2.10 GiB of proportional set size (PSS), including the
workers. This tail has fewer groups than pages. It checks every
dedicated allocation and does not exercise recycling.

[Stage C](c-packed-long-match.csv) matched **226 batches and 1,600
tables**, including 3,460 proposal outcomes and eight grants. Its
[staging file](c-packed-long-staging.csv) held 226 dedicated regions
in 2,434,269,184 bytes. More groups than logical queue slots required
the supervisor to recycle positions. At the optimal stride of zero,
each group's data still had its own storage. The [observed PSS](c-packed-cpu-supply.csv)
across the supervisor and three workers peaked at 3.33 GiB.

## Give slow jobs an earlier start

A single rare, wide slot in the corrected B workload took about 223
worker seconds over 32 attempts. At 128 queue positions the largest
B file is 2.97 GiB, so the trial could expose the workers to more
tasks without exceeding the original 6.50 GiB allowance. Inside those
open pages, [the measured B setting](../../../scripts/graph_supply/measured_batches.py)
now sends rare typed tasks of width at least 96 to the front of the
worker queue. This is the existing Stage A width threshold. The
[dispatcher](../../../scripts/graph_supply/speculative.py) reads the
role in the owning window. The same slot number in a different window
can have the opposite requirement. Other stages and queue depths retain
their rules. The controller never inspects labels or eventual runtime to
make the scheduling choice.

The [fixed-work replay](priority-cost.csv) on 56 cores gives 4.97%
charged wait in the original order and 2.04% with early dispatch.
At 40 cores it gives 10.74% and 2.04% respectively. When service
takes 20% longer the revised 56-core result is 6.33%. The forecast
retains the original ordering. Fresh jobs may allocate overflow
addresses in a different order. A strict replay fixes those addresses
and the prepared batch order and checks all digests.

In the [CPU replay](priority-match.csv), the first two consecutive
shortened B windows with a wide rare request contained 400 tables.
Six tasks moved to the front of the queue. All 41 prepared batches,
16 grants and 1,354 proposal outcomes matched, including 954 refusals.
Both [the control](priority-control-supply.csv) and [the replay](priority-replay-supply.csv)
ran with three workers. The replay consumed the control's delivery
order. It verifies the dispatch change on identical inputs. The two
wall times are sensitive to host contention and supply no production
speed credit.
