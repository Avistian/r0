# Do new synthetic problems help more than a fifth view?

Each starting model has seen 40,000 views of 10,000 distinct
training sources. A [fifth pass](context-training-results.md) with
768 labels per view gained .00063 over its starting weights on the
48 development datasets. Lengthening some contexts helped more, but
still left a gap of .07851 to the released TabICLv2 predictor.
We designed this study after observing those scores and while
[generating further candidates](scale-sampling.md). The question is
whether replacing familiar problems is worth the cost of generating
new ones. The selected recipe and original #367 decision stay fixed.

## Keep the mixture and training positions fixed

1. Reconstruct the corrected `g35-native-b1-h0-m6` selection and verify
   the complete original index. Remove all presentations of each of
   those 10,000 sources. Retain the original ownership of graphs shared
   across families. Include all three planned binary partitions, S1
   surplus and the specified prefix of each regression block list.
   Check the source, table and observation identities against the
   original inventory, reserved monitors and protected synthetic panels.
2. Select members before assigning partners. Use the original 6% mask
   policy and the same broad selection priority, with the same 51
   quotas. Require 3,334 binary, 3,333 multiclass and 3,333 regression
   examples. The graph binary groups retain 1,680 imbalanced and
   1,270 other tasks. Only labeled context can affect a priority or
   break a tie. Confirm 10,000 distinct new sources and no intersection
   with the starting bank.
3. Within each cell match equal numbers of old and new examples by
   [the existing assignment](matched_design.py). Minimize the sum
   of absolute differences in log width, categorical fraction, probe
   improvement, minority fraction and missing fraction, with the
   existing weights. Matching only determines which already selected
   table fills each original position. Require the exact family group,
   task, class count and graph binary stratum at every slot. Check
   both seeds' complete slot, class permutation and window traces.
4. Repeat the original quality and discovery coverage checks on the
   actual masked examples with the corrected replay of the fixed
   controls. Report
   all failures, the difficulty and feature profile by task and family
   for both banks, and the number of novel sources relative to each
   control. For physical overlap use the indexes actually seen in
   training. Stop before training if the replacement is ineligible.
   A source can be new to the parent yet familiar to a different
   model in the earlier mixture experiments.
5. Freeze all input digests, the index, archive and four independently
   checked schedules before reserving a worker. For a given seed,
   require identical query IDs, target values, class mapping and order
   between Fixed and Varied on the replacement bank. Across banks,
   the positions and window numbers must match. The examples, their
   values and the supervised targets necessarily differ.

## Four new runs at most, plus interruption allowance

Start each run from the corresponding 10,000-update classifier and
regressor trained from scratch. Reuse neither the optimizer nor the
weights from the fifth pass. Follow the [context training
plan](context-training-plan.md#one-additional-pass-over-the-selected-bank)
exactly for the extra pass. Keep the two original validation sets and
step-zero checks. Each cell below contains seeds 36701 and 36702.

| Training data for 2,500 updates | Fixed at 768 labels | Varied from 768 to 3,072 |
|---|---|---|
| Familiar problems | Completed fixed pair | Completed varied pair |
| New problems | First new pair | Second new pair |

Each run uses 10,000 tables once, 2,560,000 query targets and a new
cosine schedule with peak rate .0001. Fixed reads 7,680,000 labeled
positions and Varied reads 15,360,000. Use the same context length
sequence across banks for each policy and seed. Report run time,
staging and peak GPU memory. Preserve and verify the original parent
exports, model definition, optimizer, loss and preprocessing. Require
the same initial weight fingerprint and synthetic validation scores.
Keep the paid revision identical for all replacement attempts.

The six-reservation allowance for this separate study includes failed
starts, interruptions and continuations. Require room for six before
starting and a maximum below USD 2 per call. Enforce the USD 250
cumulative gross ceiling under the shared ledger lock, including
earlier reservations at full value. Never retry automatically. Finish
Fixed first. Start Varied only with room for both seeds. A verified
continuation has priority over another condition. If the allowance
runs out, report the incomplete pairs. Do not select additional work
using development scores. Keep the earlier ten-call admission rules
for the completed studies unchanged.

## Measure after training

Keep the existing 48 development datasets, labeled contexts, query
order, metric, task weights, inference and predictor count fixed.
Compute each seed's scores separately. No development data go to the
training worker. Use no held-out reporting datasets. Freeze the runs
before examining any new development scores. A missing or invalid seed
makes the affected comparison inconclusive.

* **Primary** — New Fixed minus Familiar Fixed. This asks whether
  spending the same 2,500 updates on new problems beats replay.
  Use a two-sided 95% paired interval.
* **Secondary** — New Fixed minus Start, New Varied minus Start,
  New Varied minus Familiar Varied and New Varied minus New Fixed.
  Use two-sided 98.75% paired intervals for each of the four planned
  comparisons. Keep this adjustment even if only Fixed finishes.
* **Exploratory** — Subtract the familiar Varied advantage from the
  new Varied advantage within each dataset and seed. Report this
  interaction descriptively, along with effects split by context
  length, minority recall and specificity, regression interval
  coverage and the residual gap to released TabICLv2.

For each contrast average symmetric skill differences within task,
weight each of the three tasks equally, then average the two seeds.
Resample datasets within task 10,000 times with seed 36709 and keep
both runs on each dataset together. Require a gain of at least .005,
a positive lower endpoint, both seed gains positive and no task loss
greater than .02. Prefer a new Fixed reference only if it passes
against both replay and Start. Prefer a new Varied reference only if
it passes against Start, familiar Varied and new Fixed. Otherwise
keep the existing reference. Report all means and intervals even if
the rule fails.

Matching cannot control every aspect of difficulty. The comparison
includes the shift in candidates caused by depleting the original
inventory. The intervals condition on these banks and seeds. They
describe a repeatedly used development panel. A positive result
would justify a larger independent training study. It would leave
the official operator gate and held-out reporting question open.

The [source audit](scale_candidates.py) and [pairing procedure](scale_draw.py)
feed the [selection report](scale_freeze.py). The [publisher](scale_publish.py)
reconstructs the selected bytes and rechecks the 40,000 available views.
The [offline checks](check_scale_draw.py) exercise the refusal cases on
the original signed collection.

The [offline walkthrough](scale-replay.md) follows the selection,
checks the cost of each assignment, recovers the independent input
hashes and freezes the terminal models before opening development
scores. The [nested support diagnostic](support-plan.md) examines a
separate mechanism question with fixed synthetic examples.

See the [data readiness report](data-readiness.md) for the completed
regression blocks and partial binary generation counts.
