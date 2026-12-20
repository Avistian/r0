# Checking the generator against the original sampler

The current graph version is `graph-scm-fp32-4096-v7`. The online
screen also records its own version, `graph-supply-oob-fp32-v2`.
There are three separate questions.

1. Does a paired graph at the same address reproduce the reference
   features, labels and ExtraTrees decision?
2. Do all refusals and resource failures have a recorded disposition?
3. Does sampling new short tasks and selecting them online still give
   the population chosen in #367?

This page addresses the first two. [Composition](observation.md) and
[signal](signal.md) address the third. Passing a paired implementation
test cannot validate a change of training distribution.

## Build a reference that can fail

At 4,096 rows the [reference](../../../scripts/graph_supply/reference.py)
runs the pinned source with independent random streams. For longer
tables, there is no native 60,000-row bank result to compare against.
Observe the fitted parameters and first emitted block of the original
source, then traverse its fitted nodes in topological order, drawing
fresh row noise. This traversal uses the original operators and
separate row assembly. It avoids importing the optimized distance,
aggregation and conversion routines. Both versions deliberately share
the same policy for which quantities are frozen between blocks. The
experiment tests that extension of the prior.

For each paired proposal, compute the maximum difference between the
two empirical distribution functions at every distinct observed value
of **each feature**. Equality of arrays is a sufficient shortcut for
zero. Compare missingness element by element before testing observed
values. Require every KS distance to be below 0.02. For regression,
also require target KS below 0.02. For classification require the
largest absolute difference in any class frequency to be at most one
percentage point. Compare **each** out-of-bag ExtraTrees decision, so
equal pass rates cannot hide offsetting changes. For response
transformations check the raw graph, the routing decision and the
transformed table. See the [metric](../../../scripts/graph_supply/parity.py)
and [routed comparison](../../../scripts/graph_supply/scheduled.py).

A table refused by both generators is reported separately. It supplies
no KS measurement and no accepted training input. A process timeout or
memory allocation error is incomplete until the **same address** has
a successful paired measurement. Keep the failed receipt and retry
that case in isolation with a larger allowance. The [aggregator](../../../scripts/graph_supply_audit/local.py)
rejects missing jobs, unexpected replacements and multiple resolutions.

## Matched full-width samples

The extended panel crosses the eight individual mechanisms and the
default mixture with 50 seeds and five heights. Heights are 4,096,
10,000, 10,240, 25,000 and 60,000, all with 512 predictors. Cycle
through binary, regression and four-class targets, and 0%, 25%, 50%
and 75% categorical predictors. This gives 2,250 pairs plus 315
scheduled graph jobs, including History and Nine-wide. The first 15
seeds are a subset of the 50 and should never be counted twice.

| Panel | Attempts | Refused by both | Comparable | Exactly equal | Maximum feature KS | OOB pass counts | Flips |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| [Earlier v5](v5-local-parity.csv) | 2,565 | 200 | 2,365 | 2,364 | 0.00024414 | 1,265 / 1,265 | 0 |
| [Initial v7](initial-v7-local-parity.csv) | 990 | 55 | 935 | 934 | 0.00024414 | 557 / 557 | 0 |
| [Extended v7](local-parity.csv) | 2,565 | 200 | 2,365 | 2,364 | 0.00024414 | 1,265 / 1,265 | 0 |
| [v7 variable](campaign-parity.csv) | 2,670 | 148 | 2,522 | 2,522 | 0 | 1,671 / 1,671 | 0 |

Across the extended v7 panel there were no missing results, decision
flips, p-value differences, class-frequency differences or nonzero
regression target KS distances. The only non-identical comparison
was typed binary address 1000100072 at 4,096 rows. Its maximum
observed feature KS was one row in 4,096. Both OOB p-values were zero.
The median reference and candidate times on the timed comparable
cases were 6.150 and 3.682 seconds respectively. The mixture of
mechanisms, heights and host loads precludes using this as an A100
throughput prediction.

The initial shards left 27 cases incomplete. Twenty-five mechanism
cases and two scheduled jobs were repeated with the same inputs.
Twenty-six became comparable and one produced the same refusal on
both sides. A separate interrupted shard resumed at its first
unrecorded case and added 21 rows. The final count excludes repeated
initial errors and includes all distinct proposals exactly once.

The [input records](inputs.csv) retain the original shard counts,
pre-replay incompletes and digests. The per-group results above use
the resolved measurements only. The variable sample checks high
campaign addresses, with 1,870 Stage A graph tasks, 400 Stage B and
400 Stage C. It exercises variable shapes before the separate M6
observation step. No confidence interval over an unknown population
is implied.

## Counterexamples preserved

- The v6 shortcut for a fourth-power distance in graph EM passed
  small checks. At address 1052100396, a small numerical difference
  propagated to **168 failing columns** and maximum KS **1.0**.
  Both versions still passed ExtraTrees. Keeping only the acceptance
  rate would have missed the error. The [32 slow cases on v6](slow-rejected.jsonl)
  include that failure. The implementation was removed. The [same
  cases on v7](slow-controls.jsonl) now have 21 exactly equal outputs
  and 11 paired nonfinite refusals. Both paths admitted 10.
- The [first variable reference](rejected-campaign-parity.csv)
  used a fixed routing fit length on short tables. That comparison
  had 278 failures and 14 ExtraTrees flips. The corrected reference
  leaves a holdout and uses the short support limit. The [same
  jobs](campaign-input.csv) then agreed. The change corrected the
  control and did not waive a metric.
- A History permutation exposed an incorrect correspondence between
  columns and category vocabularies. The producer now applies the
  permutation to metadata too. The [order audit](history-check.csv)
  checks the earlier affected widths. This exercise cannot guarantee
  the correctness of any future transformation.
- Even finite FP32 data can overflow in a bootstrap reduction.
  An adversarial example produced infinities in 62 of 200 draws.
  The v2 screening guard refuses numerical overflow or invalid
  arithmetic. It does not silently pass a nonfinite comparison.
  Historical v7 runs with the earlier screen remain distinct. The
  [masked replay](observation.md) checks the effect on a fresh CPU cycle.

## Disjoint rows and Equal-weight controls

For 40 fitted typed binary graphs, take four successive 4,096-row
blocks from the original fitted process and compare them to the
separately delivered draws. The [160 blocks](disjoint-draws.csv)
were exactly equal with unchanged screening. This sample covers two
balance groups and four categorical fractions. It was chosen from
accepted graphs. It cannot estimate unconditional acceptance.

For [Equal-weight](families.md), an [address replay](equal-control.csv)
covers 11,983 attempts in all 48 families from a separate variable-size
GPU schedule, including speculation. It compares the initial and final
CPU implementations on the same host. Both accepted 2,655. There were
zero changed outcomes or changed accepted model inputs. Total process
time fell from 5,743.74 to 5,411.70 seconds, about 5.8%. Several
families got slower. The [intermediate control](earlier-equal-control.csv)
isolates the earlier GP and polynomial changes. Full-width qualification
is a separate [48-family test](equal.csv).

## Reproducibility limits

The largest remaining issue for recovery is floating-point variation
across CPU implementations. In a deliberately sensitive [36-case
test](cpu-comparisons.csv), even forcing fixed library settings changed
five admission decisions between hosts. All eight jointly accepted
cases in that comparison had different prepared bytes. In two 10k
runs [209 delivered addresses changed](admission-drift.csv). This
is a diagnostic on those hosts and shapes.

Replaying a seed alone is insufficient. Keep the grant records,
actual microbatch order and digest of every prepared batch. Check it
before device transfer. [Input replay](../../../scripts/graph_supply/input_replay.py)
halts on a mismatch. The same-host recovery tests cover exact matches.
Cross-host recovery still needs an identical numerical environment or
the original prepared batches.

## A finite loss can still produce a false perfect score

The first 7,200-table Stage B run raised four floating-point warnings
on a 16,658-row regression proposal at address `4208124130`. That
proposal was refused. The warnings exposed a separate failure case.
With 64 support and 32 held-out labels near ±4 × 10¹⁸, a finite model
loss divided by an overflowing FP32 baseline returned a reduction of
**1.0**. Both the reference and the compiled routing path made the same
mistake. A final finite-score check cannot catch it.

The [routing calculation](../../../scripts/graph_supply/forest.py)
now refuses overflow, invalid arithmetic and division by zero before
scoring. Its identifier is `graph-supply-routing-fp32-v2`. New masked
and long-stage audits check the identity on routing attempts, including
refusals. Existing receipts retain their original identities.

I replayed that proposal and the very next address. The
[original pair](routing-before.jsonl) yielded a generic refusal and four
warnings. The [guarded pair](routing-after.jsonl) gave a specific arithmetic
refusal without a warning. The next table was accepted on both paths
with the same reduction, 0.9972155094, and identical prepared tensor,
label and normalization digest. The arithmetic fixture in the
[forest tests](../../../tests/generation/test_graph_supply_forest.py)
covers the false perfect score separately.
