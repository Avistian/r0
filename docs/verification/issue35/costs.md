# Cost, provenance and execution record

This screen had a $50 limit on additional Modal testing.
All 23 reservations sum to **$39.98865288**, leaving
$10.01134712 unused. The earlier ledgers carried $324.97814160.
Combined reservations reached $364.96679448 under the $375 gross
ceiling. A reservation is a conservative budget charge. The ledger
keeps it even if the request failed. The [attempt register](attempts.csv)
lists the source, app identifier where available, worker duration and
state digest for each attempt.

## Three different dollar amounts

| Work | Reservations | Reserved USD | Modeled worker USD |
|---|---:|---:|---:|
| Initial transport and hardware checks | 4 | 5.17504 | 0.41377 from two returned durations |
| Reconstruct original starting weights on CPU | 1 | 1.29376 | 0.00061 |
| Original training, subsequently excluded | 8 | 15.46616 | 6.83292 |
| Repair pilot and new qualification | 2 | 2.58752 | 0.79107 |
| Matched repaired training | 8 | 15.46616 | 7.35870 |
| **Total** | **23** | **39.98865** | **15.39707 from 21 returned durations** |

The modeled subtotal multiplies returned seconds by the
[published rates](https://modal.com/pricing). A single-use A100 80 GB,
four cores and 24 GiB cost $0.00085268 per second under this model.
The short CPU run used two cores and 8 GiB at $0.00004396 per second.
The model excludes unobserved startup, transfer and storage. The
[budget guard](../../../scripts/architecture35/budget.py) also reserves
startup time and an overhead allowance. The caps were $1.29376056
per survey or CPU booking and $1.93327056 per training segment.

The [scoped billing report](posted.json) for 19:00 through 22:00 UTC
on 20 December lists **$15.42179490** across 22 matching applications,
including $7.37105687 for the eight repaired training runs. Amounts are
**NOT_SETTLED**. The first request had a $0.00353310 charge even
though it returned no duration. The second request and the temporary
staging volume had no matching line. Their amounts remain unknown.
The [billing API](https://modal.com/docs/sdk/py/latest/Environment#billingreport)
excludes incomplete hours. The interval ends after the last worker and
volume release. It does not resolve billing adjustments or charges that
lack a matching object ID.

No generation was purchased. The comparison reused the archive, including
the original class order and window order. Local inference time and the
repository tests are outside the Modal charge.

## What happened on each attempt

1. The first request lost name resolution. The second hit a client deadline
   with the large input. There is no returned worker result for either.
   Both reservations stand.
2. We [staged](../../../scripts/architecture35/stage.py) the 6,117,769,216
   input bytes as 92 compressed pieces totaling 3,372,851,798 bytes in a
   temporary volume. Subsequent GPU workers read them from a read-only mount
   and verified the reconstructed data digest. We released the volume
   after the last GPU result. A second local build from the pinned ZIP
   matched the original manifest and every input byte.
3. The next survey reached PyTorch's graph recompilation limit. The
   [screen](../../../scripts/architecture35/screen.py) clears compiler
   wrappers between disposable networks and sets a bounded recompile
   limit. Review also caught a rotary coordinate shift in C1. We
   corrected it before the fourth survey and discarded the earlier
   capacity observations.
4. The fourth survey qualified the original 7,500 updates. ARM CPU and
   training-host initializations differed despite identical seed numbers.
   We discarded the mismatched local outputs and used a CPU job in the
   training image to reproduce the actual initial states. Every opening
   fingerprint matched. The repaired worker saves its initial weights
   directly.
5. The [diagnostic](diagnostic/README.md) led to a synthetic-only repair
   pilot. The next hardware survey used the selected recipe. All eight
   new training calls completed 5,000 updates with no continuation.
   Each saved the initial, midpoint and final states. Both seeds saw the
   same active-specialist counts across architectures. Each used all
   428 tensors shared with A. C1 and C2 had two additional tensors
   apiece across the two specialists.
6. A local C2 step-zero evaluation for seed 36701 stopped after dataset
   44 without writing a prediction file. We reran that entire evaluation
   from the same opening fingerprint. No partial data were used. This
   did not launch a new worker or change the experiment.

## Source and data integrity

We regenerated the Git archives from all ten recorded revisions and
checked the SHA-256 of both the tar and the recursive payload tree for
every booking. The repair pilot, its survey and every repaired cell
used the same payload tree. Local reporting changes account for the
different commit IDs and tar hashes. The [reproduction guide](reproduce.md)
pins the manifest, data, schedules and payload. The [audit](../../../scripts/architecture35/audit.py)
verifies each running interval against the schedule, task counts, elapsed
time, model fingerprints, logged operations and executed matrix work.

The original and repaired runs have equal opening fingerprints within
each arm and seed. We checked common tensors directly across arms. All
428 control and interleaved state tensors changed between each pair of
snapshots, as did all 430 for each compressed model. Tensor changes alone
are weak evidence for useful learning. The independent label interventions
and development results address that question.
