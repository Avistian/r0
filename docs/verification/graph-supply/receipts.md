# Which data did the learner consume?

A window identifies a contiguous portion of a stage. Workers own
candidate addresses. The first ready group can reach the learner
before a group requested earlier. Neither the delivery order nor the
work on rejected candidates is implied by the seed alone.

1. Before training, expand the approved three counts and master seed.
   Bind every window to the stage, first table, length, seed and digest
   of its groups. Give both specialists the same layout in
   [Session](../../../scripts/graph_supply/paired_session.py). The seed,
   all three counts and the stage inventory digest travel in both plans.
2. The supervisor records new page grants in allocation order and the
   relevant grants for the delivered slots. Check addresses, class
   counts, group identity and accumulation boundary against the
   [independent ledger](../../../scripts/graph_supply/input_receipts.py).
   For replay, compare against the original tape as well.
3. The [loader](../../../scripts/graph_supply/pinned.py) hashes the three
   arrays and the ordered slot metadata while the source page is leased.
   The CPU training path takes an owned copy and checks its post-normalization
   bytes before training. This catches writes through a NumPy view as
   well as ordinary in-place tensor mutations. The GPU path checks
   tensor versions and synchronizes the staged transfer before releasing
   the source. It does not independently hash device memory.
4. Save both specialists together, only at a complete window. Bind the
   committed byte prefix of the event journal to that checkpoint.
   Rollback follows the verified parent offsets, so an abandoned retry
   cannot replace an earlier committed window. Require the complete
   planned table count and final validation for each head. For a fresh
   B or C, start with the actual pair transferred from its predecessor.
   A changed allocation or a missing predecessor stops the transition.

## What a partial run can establish

The [online exercise](verify_online.py) uses a real sequence of inputs
from the [short chain](short_chain.py). It requests `partial=True`,
uses small CPU networks and an injected clock, and slices the training
objective for memory while keeping each group's actual table weights.
It takes the newest checkpoint away, restores the previous pair and
consumes the regenerated suffix. For a complete match require identical
ordered inputs, weights, optimizer state, watch histories and validation
results. A partial checkpoint cannot serve as promotion evidence.

An initial verification attempt compared the global arrival order of
overflow grants. It stopped with a journal mismatch after both traversals.
All 45 input groups matched byte for byte and in delivery order.
The 158 grants also matched by address, but two windows had interleaved
allocations. These ledgers use disjoint address ranges. The corrected
check compares the original sequence of grants **within each window**
without sorting away an ordering error in any window. It also checks
the full learner order across all windows.

A projection of host limits does not prove process recovery. These tests
exclude a host change, a CUDA optimizer restore on a different device,
and the behavior of a long-running network after a real interruption.

## Verification of both saved trajectories

The initial check stopped after writing both final checkpoints. The
first rerun of the revised checker stopped during window seven under
local memory pressure. Neither process reported success. Instead of
treating the rerun as complete, [an independent reader](saved_pair.py)
checked the two complete trajectories from the first process.

Each of the three checkpoints, its exact journal prefix, identities and
counts passed the digest and consistency checks. The preserved first run
and restart consumed the same **45 groups and 158 grants**. For the
second half, all 24 repeated updates or partial accumulations and both
validation records matched field for field. The model tensors, optimizer
moments, validation counts and health state agreed exactly on CPU.

| [Prepared-group drill](saved-pair.csv) | Unique tables | Updates | Repeated tables | Repeated updates |
| --- | ---: | ---: | ---: | ---: |
| Classifier | 1,584 | 17 | 792 | 9 |
| Regressor | 816 | 15 | 408 | 7 |

An update here is an optimizer change. Several groups can accumulate
toward one update. The earlier [sliced drill](stability.md) used different
accumulation boundaries. The full prepared-group drill supplies a check
on the implementation of replay. Its partial campaign cannot be promoted
to another stage. No additional GPU run was made.
