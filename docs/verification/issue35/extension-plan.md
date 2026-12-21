# Another 5,000 updates on new synthetic problems

Written after [10,000 updates](medium/README.md) and before any
accelerator work on this continuation. The largest mean advantage
over the control was 0.00233 and changed sign on deleting one
multiclass dataset. One more matched block tests whether the difference
grows. The original two seeds, development tasks and mixture remain
fixed. There is no search over checkpoints or additional training
in response to intermediate scores.

## Data amendment before GPU qualification

The initial plan below assumed that the original inventories were
the only available regression candidates. A CPU check of the smaller
draw found only 2,636 regression slots passing both learnability
probes, down from 3,305. Before completing the binary proposals, I
located the archived regression blocks from the [replacement
study](../issue367/tabicl/scale-sampling.md). The code digests, origin
records and measurement receipts match. Include surplus plus the
first qualifying prefix for each family. Native ends at block 117,
History at 114 and Nine-wide at 113. These blocks take the number of
eligible extra regressions to 2,249.

Prefer the original full 10,000-source replacement algorithm with two
disjoint views per source, matching each old position within its cell.
Check the full quota, the independent membership reconstruction, the
position traces for both seeds and the original quality filters. If
there are too few candidates or a population threshold fails, retain
the failure and apply the smaller design below to the same augmented
inventory. Never bypass source, code or data integrity failures.
Reject both draws if neither passes. Train on one locked draw only.
This decision uses synthetic support measurements before any model
trains on these data.

## Initial training data plan

Reproduce the 10,000-source parent draw before removing all of its
sources. The other archived search draw shares 6,654 physical sources
with this one. Replaying that archive would obscure how much new data
the models see.

- Use the remaining candidates from the corrected #367 inventory and
  the complete [binary supplement](../issue367/tabicl/scale_binary.py)
  of 3,008 requests, split into 11 local CPU partitions. Preserve the
  attempted draws, refusals, admission rules and labeled-context
  measurements. Disallow intersection with the parent, monitors and
  protected synthetic panels. Reconstruct missing original payloads
  from their approved source ledgers and verify the resulting bytes.
- Apply the same `g35-native-b1-h0-m6` priority function, 6% mask rule,
  51 cells and task, class and imbalance quotas as the parent. Fill two
  passes through its slots. Within a cell of size n choose ceil(n/2)
  fresh problems. Match the first half of the positions to all members
  and the second to the first floor(n/2) members. Use the original
  context distances. Forbid pairs that put the same source twice in
  an update for either seed. The two halves use windows 0–1 and 2–3.
- Require 4,986 sources with four disjoint draws and 28 with two.
  Verify row disjointness, both exact slot and class orders and absence
  of duplicate prepared inputs across the full 60,000 views and 96
  monitors. Recheck the weighted slot profile against the original
  quality floors. Compute the discovery coverage on distinct problems
  only. Report shifts in the realized mixture, including difficulty.
  This smaller draw cannot support the full 10,000-source replacement
  experiment described in [the earlier plan](../issue367/tabicl/scale-plan.md).

## Start from the six exact checkpoints

Keep A (TabICL-like), B (interleaved) and C1 (latent rows) with seeds
36701 and 36702, separate medium-width specialists and four views per
update. Bind each initial state to its own final 10,000-update checkpoint
by SHA-256, recipe, step and weight fingerprint. Follow the #367
continuation protocol with a fresh FP32 Muon optimizer. The previous
cosine schedule finished at 1e-7. Warm up over 50 steps to 0.0001 and
decay to 1e-7 over the rest. Keep the existing clipping, precision and
training rules. The continuation uses relative steps 0, 2,500 and
5,000, corresponding to cumulative steps 10,000, 12,500 and 15,000.
Resume interrupted segments with the continuation's exact optimizer,
weights, RNG, task counts, recipe, code, survey and cursor.

Use the same [independent health checks](long-plan.md) at relative
steps 1,500, 2,500 and 5,000. Require both the worker and the independent
CPU confirmation for each final cell. Stop on nonfinite training or
midpoint regression collapse. Check opening predictions against the
previous final predictions. Never upload real development data.

## Budget and hardware

The same $50 gross authorization has $25.50699272 left after reserving
$24.49300728. No new allowance. Keep one shared locked medium ledger.
Qualify all three layouts on a single A100 80 GB at 4,096 and 10,240
rows by 512 with both specialists. Verify operator dispatch and time
64 updates per layout on the new stream. As before, allow 15% timing
headroom and 1,300 productive seconds a segment. Fund all six cells
before starting. Allow up to 12 training reservations including
interruptions. Survey plus 12 segments costs at most $24.49300728.
Require a unique lease and no automatic training retries. Retain every
reservation, including failures. Do not start a shorter or unpaired
alternative if the complete design fails admission.

## Decision

Score only the same 48 local development datasets after training. Keep
each dataset paired across models and seeds. Use the same task-balanced
Skill, one prediction per task, 10,000 stratified bootstrap replicates
and seed 36709. Use the 15,000-step endpoint for the decision. Report
95% intervals and also 98.75% paired intervals against A, adjusting for
two challengers and two medium endpoints. This adjustment does not
remove prior use of the panel for development.

Require the original 0.01 average gain over A, task floor of −0.02 and
peak memory at most 64 GiB at 10,240 × 512. For a promotion here also
require both seed gains positive and the adjusted lower endpoint above
zero. Report per-task effects, sensitivity to dropping one dataset,
minority recall, regression collapse, changes over time and measured
throughput. If there is no supported winner, retain A as the reference
and distinguish speed from predictive quality. No reporting panel
enters the decision.

## Additional measurements frozen before qualification

Use the [validation plan](monitoring-plan.md) during the continuation.
The 18 historical local checks at 0, 5k and 10k use two fixed splits
of nine development datasets. All six histories passed. Pin their
aggregate digests and require them before staging and submitting. For
each continuation also run the same 256 synthetic problems at relative
0, 1k, 2k, 3k, 4k and 5k. Include six such passes in the budget estimate.
Flag a task drop greater than 0.02 and stop on nonfinite results or
regression collapse across the four heights. These alerts are
descriptive in #35. The paired production session blocks on a drop.
Recheck the fast development protocol locally at 15k before considering
the endpoint. Match the private 10k query digests by re-encoding each
opening prediction file with the old model metadata.

After the required survey and its timing measurements, use remaining
time in the same reservation to check both heads of A, B and C1 at
25,000 and 60,000 total rows by 512, in addition to the earlier 4,096
and 10,240. Use fresh disposable models, the learner's normal context
size (18,750 labeled rows at 25k and 48,000 at 60k),
a warmup and a single timed training and inference pass per extra case.
Record OOM and omit remaining cases explicitly if less than 100 seconds
remain before the worker's internal deadline. There is no separate
reservation, change to the ranking rule or evidence of predictive quality
from random input tensors. Keep the 10,240 × 512 screen as the sole
memory check in the promotion decision.
