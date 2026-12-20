# How to reproduce and interpret the supply measurements

## What counts as a table

The question is whether one bounded CPU pool can feed a real A100 learner
and keep up with a faster target consumption rate. The producer emits a
synthetic table, runs admission checks, encodes features, normalizes support labels
and stages query labels separately. The consumer reads every element in all
three arrays. A raw draw, a queued result or a rejected task earns no throughput
credit. In the later tests, a single fitted graph can supply up to four
disjoint draws. We report both counts. No measured task comes from real
data. The A100 training tests start from random weights and include full
optimizer updates. The recovery tests restore states created inside the
test. No pretrained checkpoint is used or exported.

The base is the head of #426, `d2ff1d46fa5be0738264b208fcdbc0cdcc3fa328`.
The source counts in [the frozen stock](../issue367/tabicl/context-catalog/scale-stock.csv)
are 9,351 graph-based and 649 Equal-weight tasks. The requested engineering mix
rounds those to exactly 187 and 13 slots per 200 at 4,096 rows.

| Slot source | Total per 200 | Regression | Classification |
| --- | ---: | ---: | ---: |
| Typed graph | 70 | 6 | 64 |
| Native graph | 39 | 18 | 21 |
| History | 39 | 18 | 21 |
| Nine-wide | 39 | 19 | 20 |
| Equal-weight | 13 | 6 | 7 |

Typed blocks schedule 59 binary and five multiclass jobs at this height.
Every attempt has a unique address. Within a slot, refusal preserves the source
and class count. Near the end of a finite run, extra jobs may compete for the
remaining source and task-head quotas. Reported rates include this work. The
counters for the two streams advance independently. A slot identifies the
role. The address identifies the sample. Completion order depends on scheduling.

Taller tables contain only graph sources. Reweighting gives 75 typed, 42
native, 42 history and 41 nine-wide per 200, with 65 regression slots. Smaller
tall runs take the exact shuffled prefix. All delivered arrays have 512
physical predictors, with no padding or copy-up from smaller shapes. The
`active` count records the columns varying on the screen's labeled prefix.
Naturally constant columns still cost the learner work.

The first delivery test uses an online projection of the #367 sources. It preserves the requested
aggregate shares, honors the source-specific response transformations, and
exercises width 512. The #367 selection experiment also filled 51 inventory
cells and ranked candidates offline. There is no claim of reproducing those
cells, their rare-class balance or the old bank's accuracy. An offline
bank builder must still account for its own selection and rejection costs.

## Stronger sampling check

In the long source-share test, 1,294 of 4,483 delivered typed binary tasks
had a minority class between 32 and 612 observations. Another 134 had fewer
than 32 observations. The frozen draw called for 1,680 imbalanced binary
slots in 2,950. To isolate the extra rejection cost, the second stage-one
test uses `graph-supply-stratified-4096-v1`. Its target is still 187 graph
tables and 13 Equal-weight per 200. One History regression per 10,000 moves
to Equal-weight to meet that rounding request. All other 49 cell counts match
[the original stock](../issue367/tabicl/context-catalog/scale-stock.csv).
This includes exactly 1,680 rare and 1,270 ordinary graph binary slots.

The [replacement rule](../issue367/tabicl/scale-sampling.md) requires 32 to
612 minority labels out of the first 3,072 for the rare stratum. The other
stratum must have more than 612. A mismatch refuses that address. Retries and
extra candidates compete for the same source, class count and stratum. The
auditor verifies the observed count on every delivered imbalanced task as well
as the final cell counts. The new schedule does not reproduce the original
offline quality ranking, bank deduplication or separate 6% mask selection.

The follow-up schedule `graph-supply-stratified-4096-v2` assigns a
compatible binary result to either open stratum. Each scheduled ordinary
slot allows one worker to accept either class balance. A failed request or
a successful rare example returns that permission to the queue. At the end
of the schedule all outstanding draws may compete for the remaining slots.
The delivery step checks actual counts independently, including any surplus
ready tasks. Neither the sampled classes nor the targets change. The log
keeps the original request, the allowed strata, the observed stratum and the
minority count. Every delivery must still satisfy the same final histogram.

## How generation scales

The historical `graph-scm-fp32-4096-v5` trial and the current
[`graph-scm-fp32-4096-v7`](parity-checks.md) use the pinned official prior through the same
source check as #366. Each worker owns a single request at a time. NumPy
and Torch draw from request-local streams in that process. The initial prior
config, DAG and fitted modules stay fixed for a table. At 4,096 rows the
native stream retains one-pass sampling and the typed stream uses independent
calibration. Above that height, every stream uses separate 4,096-row
calibration, then emits slabs of at most 4,096 rows, including the exact tail.
The first emission selects the root distributions, covariance and projections,
feature weights and node effects. Subsequent slabs reuse them. Resampling the
prior for each slab would splice multiple tasks into one table.

Inputs and regression labels are float32. Class targets remain int64. The
large all-tree gather is tiled over rows. Parent projections write to one
buffer and preserve reduction order. Repeated inputs can share distance work.
SIMD screening narrows the candidates for noninteger powered distances and
recomputes near ties with Torch. For very large EM calls, the low-probability
tail uses estimated distances and contributing candidates use exact refinement.
This numerical change is one reason the prior has a distinct version and the
evaluation compares complete tables.

The generator fits the out-of-bag filter, routing and response calibration
with a maximum of 4,096 rows. At 4,096 rows the labeled prefix is 3,072.
Use the first 4,096 labeled support rows or the full support if shorter.
The prior has exchangeable samples.
Routing fits use at most 2,048 rows. The model's separate preprocessing stage
uses the learner's support set, up to 48,000 rows, exactly as the existing
input path does. It never fits on the 12,000 query labels. The generator and
filter never fit on a 60,000-row table.

The admission path checks target support and aliases, then uses the #367
25-tree, depth-six ExtraTrees OOB test. Dense fits use independent row-wise
split accumulation with the pinned estimator's bootstrap and random cut
streams. For tied or tightly clustered regression responses the pinned
estimator is used explicitly, and classifier routing also uses scikit-learn.
The recorded engine names distinguish these cases. No failing filter is
turned into an acceptance. History and nine-wide route before screening their
transformed target. The nine-wide cutoffs are taken from the eight frozen
ordinary blocks, using their context-only ranking. They replace a 1,152-table
offline ranking operation. See the [response code](../../../scripts/graph_supply/routing.py)
for the cutoff values and ledger digest.

`equal-weight-512-fp32-v5` draws from the real Equal-weight proposal schedule
with fixed width. The census takes the first address of each family in each
regression, binary and four-class stratum in two successive blocks. All 288
proposals go through the same production functions as live deliveries.
The exact analytic GP has a 1,024-row contract and is counted as a refusal
at 4,096. Graph GP is a separate mechanism. A family with zero admitted
examples in six draws may simply have failed the filter on the draws observed.

## Demand and input wait

The [A100 specifications](https://www.nvidia.com/en-us/data-center/a100/)
give a dense BF16 peak of 312 TFLOP/s. The demand clock uses three times the
forward matmul count for a training example. It includes the rank grouping,
induced column attention, row attention, in-context attention, query-dependent
attention scaling and decoder in the paper-size v2 layout. It uses classification
for both heads to avoid granting the longer regression decoder extra time.
The tests compare the analytical expression with PyTorch's matmul counter on
the actual model. This convention excludes rematerialization and optimizer work.
A different architecture, grouping rule, context split or learner profile needs
a fresh demand calculation.

| Rows | Labeled support | Forward TFLOP | 30% tables/s | 40% | 50% |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 3,072 | 6.175 | 5.053 | 6.737 | 8.421 |
| 10,000 | 7,500 | 16.080 | 1.940 | 2.587 | 3.234 |
| 10,240 | 7,680 | 16.509 | 1.890 | 2.520 | 3.150 |
| 25,000 | 18,750 | 47.024 | 0.663 | 0.885 | 1.106 |
| 60,000 | 48,000 | 156.546 | 0.199 | 0.266 | 0.332 |

Use `rate = 312e12 × MFU / (3 × forward_flops)`. A batch consumes a compute
interval of `batch_size / rate`. Start the stopwatch after cold fill and stop
after the last interval. The gate charges *all* extra elapsed time, including
scheduling and timer overhead, to `wait = 1 - delivered / rate / elapsed`.
The separate input-wait column counts late staging and consumer reads.
The gate requires every requested table, the exact source and task-head
counts, a complete trial with no unhandled worker failures, and wait strictly
below 5%. Cold start is reported separately. A short job can spend a greater
fraction of total wall time on startup.

The queue uses two shared batch buffers. Each worker may hold one completed
table locally awaiting a transfer grant. The timed consumer stages one next
batch while the prior batch computes. Cold fill stops at two compatible
batches. Producer-local ready tables are additional memory, bounded by the
worker count. They persist only within one trial. Spare work, refused draws,
unused successes and in-flight draws are all logged separately.

## Interpreting the files

- `packets.csv` binds source commits, source archive hashes, app and call IDs,
  runtime versions, report hashes and gross reservations. The adapter verifies
  the returned bytes before parsing. The offline audit rebuilds the exact Git
  archive and checks the expected CPU-only host and pinned resource limits.
- `mechanisms.csv` contains four attempts per cell. A kernel is an isolated
  512-input, 512-output function. A graph forces a whole DAG to one mechanism.
  A filter starts its fit timer with inputs resident. For filters use
  `median_fit_s` for the fit and `median_wall_s` for the full isolated case.
  Wall medians and nearest-rank p95s use completed cases. Total wall time
  and peak RSS include refusals. The five nonfinite MLP refusals remain visible.
- `equal.csv` includes raw draws, the screen outcome, and packed admissions.
  The admitted time includes the full path. The displayed p95 with two draws
  is the maximum of the completed draws. Treat these small cells as diagnostics.
- The RSS columns are Linux child lifetime high-water marks from `wait4` or
  `getrusage`, including imported libraries and shared pages. They are in KiB.
  Neither summing these maxima nor quoting the container reservation gives
  actual simultaneous resident memory. Worker guards constrain extra virtual
  address space. The container memory request and ceiling are 128 GiB.
- `parity.csv` compares the original and revised algorithms on identical
  addresses. At 4,096 rows the reference calls the pinned sampler directly.
  The pin has no equivalent 60k continuation. The independent tall reference
  traces the first official emission and replays its fitted nodes in a separate
  traversal without the candidate's slab loop, root wrapper or fast kernels.
  The original pin already executes these graphs in float32. All comparisons
  use that baseline precision. Timing of a tall reference includes observation
  of the first emitted block and a separate traversal of the graph.
  Each comparison tests all 512 marginal empirical CDFs with the strict
  KS threshold 0.02. It checks matching missing positions, regression target
  KS, class fractions within one point and the exact OOB decision. Scheduled
  cases also compare the unmodified inputs and the chosen route. Mutual
  refusals have no comparable table. Timeouts stay incomplete on that host.
- `delivery.csv` reports the CPU demand trials. `sources.csv` separates fixed
  proposal-panel counts from live task-head quotas. The two refusal files keep
  unsuccessful attempts in their respective denominators. An independent audit
  reconstructs the scheduled roles, unique addresses, delivery accounts, batch
  timestamps, nominal compute, input blocking and final verdict.

The CPU clock, the real optimizer updates and the accelerated transfer check
answer different questions. [A100 results](a100.md) records the costs, matched
comparisons and timing conventions for the latter two.
