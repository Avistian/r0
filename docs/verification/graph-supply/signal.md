# Do the short tables still make useful training tasks?

**Short supports change the diagnostic.** Of 10,000 published selections,
9,547 had useful signal on the original pair of tests. Shortening each
of those tests to the corresponding new support budget left only 5,606.
The new variable-size cycle had 5,873. A second problem survives this
comparison. A single split predicted the labels unusually well on 343
fresh binary tasks, versus 32 in the shortened archive.

These are checks of **synthetic training inputs**. A count of useful tasks
does not measure transformer accuracy. These rows already participated in
a generator's admission checks. No real evaluation data or model weights
enter this analysis.

## Keep the comparison fair

1. Recover the exact 84 batches from the [masked cycle](observation.md).
   Replay the original graphs and disjoint draws on their original
   addresses. [Reconstruction](../../../scripts/graph_supply_audit/contexts.py)
   captures raw features and labels from the labeled prefix just before
   packing. Reject any difference in the delivered input hash, including
   the order, labels and normalization. Keep only the labeled prefix for
   diagnostics.
2. Recover each published selected presentation from the verified #367
   synthetic bank. Check hashes, declared kinds, missingness and task type.
   Pair by source, exact class count and requested typed binary balance.
   Rank within each cell by width with stable identity tie breaks.
   [The pairing](../../../scripts/graph_supply_audit/quality.py) transfers
   one History regression to Equal-weight to respect the engineering
   quota. No score, new mask, rejection count or target outcome breaks
   a tie. Widths can still differ. The original population was selected
   using the full-support diagnostic. The fresh tasks had no such ranking.
3. Permute each labeled prefix deterministically and divide it into
   three disjoint parts. For a fresh prefix of size `s`, take
   `floor(s / 3)` rows per part. On the archived side keep the first
   that many rows from each original part of 1,024. Up to two leftover
   fresh rows are omitted. Each test now gets the same row budget for
   both members of the pair. The [receipt](signal-receipt.csv) binds
   the trace, recovered groups and 10,000 pair results.
4. In each part fit on the first 60%, rounded down, and score on the
   rest. Use the existing context-only numeric preprocessing, dropping
   columns unobserved on the fitting rows. Use 24 LightGBM trees with
   12 leaves, one thread and a minimum leaf size proportional to the
   fitting count, at least two. The reference setting is 20 at 614.
   For classification use multiclass Brier loss against the fitted
   class proportions. For regression use squared loss against the fitted
   mean. A zero baseline makes the reduction undefined. Count such cases
   explicitly and keep them in the denominator of the useful fraction.
5. The [original rule](../issue367/tabicl/contrast_probes.py) calls a
   task useful if **both** of the first two reductions, each computed as
   `1 − loss / baseline`, are between 2% and 98% inclusive. Hard tasks
   have both reductions between 2% inclusive and 15% exclusive. Keep
   the third part separate and repeat that evaluation after shuffling
   only the training labels of the third part.

## What changes with support size?

| Population | Binary useful of 3,334 | Multiclass useful of 3,333 | Regression useful of 3,333 | Total useful | Hard |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selected archive, full support | 2,926 | 3,316 | 3,305 | 9,547 | 921 |
| Same archive, shortened | 1,478 | 1,917 | 2,211 | 5,606 | 249 |
| Fresh variable-size cycle | 1,671 | 1,930 | 2,272 | 5,873 | 248 |
| Fresh with trial replacements | 1,805 | 1,930 | 2,289 | 6,024 | 257 |

See the [full breakdown](signal.csv) and [post-selection results](replacement-signal.csv).
For fresh inputs the third-part median reduction was 48.8% with intact
labels and −29.0% under the shuffled control. Reductions were positive
in 8,096 and 924 of 9,986 defined third-part tests, respectively. The
shortened archive medians were 25.9% and −29.3%. These figures describe
different priors, previously selected examples, widths and difficulty.
A greater reduction can simply mean an easier problem.

The fresh cycle declared at least one categorical feature on 6,629
tables. At least one actually varied among observed labeled values on
6,545. Of 108,130 categorical columns, 95,381 varied. Among 565 tables
wider than 64 columns, 531 also had more than 64 varying columns. Across
all features 269,801 of 288,710 varied. This counts observed values only.
An otherwise constant column with a varying missingness indicator can
still carry information.

## Is one feature enough?

Use the [frozen split learner](../issue367/tabicl/binary_signal.py).
On each of the first two fitting sets find one best feature split, with
at least eight fitting rows per leaf. Missingness is a possible split.
For categorical columns, order categories by class frequency estimated
only on the fitting rows. Require a symmetric Brier skill of at least
0.80 on **both** corresponding test sets. For positive baseline loss
this means the stump loses at most one ninth as much as the prior.
The [challenge](../../../scripts/graph_supply_audit/shortcuts.py) then
freezes the first split and its prior. Score it on the entire third
part and score it again after permuting the third part's labels.
Neither score can promote a task into the shortcut group.

| Binary population | Both splits pass | Same feature | First split passes on third part | Also passes after shuffle |
| --- | ---: | ---: | ---: | ---: |
| Shortened archive | 32 | 26 | 9 | 0 |
| Fresh | 343 | 306 | 293 | 0 |

[The detailed counts](shortcuts.csv) show 318 of the 343 fresh flags
came from the two typed arms. In regression, 52 fresh tasks had at
most two target levels. All 52 also had at most two across their complete
labeled prefixes. Eight archive tasks met this definition only after
shortening. All 10,000 pairs agreed on both primary flags between the
separate split challenge and the [main comparison](../../../scripts/graph_supply_audit/quality_cycle.py).

## What would fixing these two defects cost?

I ran an isolated [redraw experiment](../../../scripts/graph_supply_audit/replacements.py).
Every unflagged slot remained unchanged. For each of the 395 flagged
positions I requested a fresh fit with the same rows, width, source,
class count, observation request and typed balance quota. The sampling
range starts after the last address of the 50M plan. As in the original
cycle, masks derived from fresh content can change. Every accepted
candidate had to pass the normal generator, presentation and OOB checks.
Take the first without either shortcut. Never rank by LightGBM score or
third-part outcome. This test did not alter the production prior.

- Of [2,800 new proposals](replacement-cost.csv), the generator refused
  2,344. The diagnostic excluded another 58 simple binary and three
  two-level regression tasks. All 395 positions were filled.
- Unique graph fits represented in the cycle rose from 7,491 to 7,731.
  Additional disjoint draws fell from 1,859 to 1,619. Equal-weight
  remained at 650. No graph contributed more than four distinct draws.
- The initial check cost 6.00 CPU seconds. Additional draws and checks
  cost 372.89 CPU seconds. Relative to 5,235.60 CPU seconds in the
  original local cycle this adds **7.24%**. This excludes the archive
  audit and LightGBM diagnostics. [Cost sensitivity](window-pricing.md)
  charges this amount separately from the new observation rule.
- The corrected cycle retained 6,639 tables with categorical predictors,
  1,148 with missingness, 1,724 imbalanced binary tasks and the same
  physical widths. There were no remaining flagged tasks by construction.
  The useful counts increased by 134 binary and 17 regression examples.

[The original numerical rules](../issue367/tabicl/matched_coverage.py)
permitted at most 166 simple binary and 33 low-cardinality regression
tasks. Fresh inputs exceeded both. The new totals clear these adapted
cutoffs and the 1,667 useful-task floor for each task type. The original
tests used full tables, additional near-duplicate checks, source ranking
and joint coverage comparisons. Short-support diagnostics cannot certify
those conditions. The post-selection table is a counterfactual on one
cycle. It is not a new mixture winner, a pass of #367, or an end-to-end
timing. Keep the archived selection and measured generator results intact.

## What changes when the screen runs before acceptance?

A separate [streaming experiment](../../../scripts/graph_supply_audit/screened.py)
starts at the same 10,000 planned positions. It retains the normal
proposal stream. After the ordinary OOB and presentation checks accept
a table, the worker applies the two rules to its labeled prefix. A
failure records both the raw acceptance and the new refusal. The slot
asks for another proposal through the ordinary scheduler. Only the local
audit installs this check. Earlier A100 results used no such screen.

| Streaming outcome | Count |
| --- | ---: |
| Proposals | 29,412 |
| Normal generator refusals | 19,145 |
| Simple binary refusals | 214 |
| Two-level regression refusals | 53 |
| Delivered | 10,000 |

Of the 214 excluded single-split cases, 176 also passed the third-part
check. None passed it after shuffling. The [screen itself](stream-screened-cost.csv)
used 6.42 worker seconds. This excludes the much larger cost of making
the inputs. Total [two-worker service](stream-cpu-supply.csv) was
5,171.40 seconds and elapsed time was 2,601.24 seconds. These are local
measurements on a shared machine. Their difference from the earlier
cycle cannot identify the cost of the new rule by itself.

The [slot comparison](screen-moves.csv) explains why **267 exclusions**
can replace **395 original flags**. Compare the slot, proposal address,
original fit and draw number. Of the 343 original binary flags, 142
were directly refused. Another 184 changed in slots involving disjoint
draws and 17 changed with overflow grants. All 52 original regression
flags were directly refused. Another 73 exclusions arose on newly
sampled candidates. Of the 9,605 previously unflagged tasks, 9,051
retained their addresses and draw identities. These are address
comparisons. The data are regenerated separately to check values.

A rejected sibling ends its graph chain. The corrected cycle delivered
7,540 fresh graph fits, 1,810 extra disjoint draws and 650 Equal-weight
tables. It preserved every slot's height, width, source, requested
class count and typed binary balance. The [observation census](stream-observation-census.csv)
shows 1,148 graph tables with missingness, including 680 masked
supplementary tasks. The census includes 86 refusals after a mask.

## Check the delivered support rows again

I reconstructed all 84 delivered groups from the screened run and
repeated the separate [quality measurement](../../../scripts/graph_supply_audit/quality_cycle.py).
Every batch digest matched. The paired archive identifiers, shortened
measurements, saved measurements, arms, class counts, heights and support
sizes matched the first experiment in **all 10,000 positions**. The
[second receipt](corrected-signal-receipt.csv) binds these results to
a different stream.

| Diagnostic | Before | With the screen | Shortened archive |
| --- | ---: | ---: | ---: |
| Useful on both parts | 5,873 | 6,037 | 5,606 |
| Single-split binary flag | 343 | 0 | 32 |
| Two-level regression flag | 52 | 0 | 8 |
| Any missing feature values | 1,140 | 1,148 | 1,114 |
| At least one varying categorical feature | 6,545 | 6,515 | 7,185 |
| Physically wide | 565 | 565 | 861 |

The [full breakdown](corrected-signal.csv) still has fewer wide and
categorical tasks than the archive. Of 10,000 fresh records, 9,051
matched on every field. The other 949 include later draws affected by
an earlier refusal. In the paired comparison, 309 became useful and
145 lost that status. The net increase is 164. The diagnostic reuses the
definition of each flag, so zero means the screen implemented its rules.
It cannot show that the model learns more, or that other shortcuts have
disappeared. This 10,000-table cycle predates the
[routing overflow guard](parity-checks.md).

## Check the same supports under four different permutations

Changing only the split is enough to find residual single-feature
solutions. In the 10,000-table cycle, the two-part rule flagged 343
binary tasks at admission. It would flag zero after screening on the
same split. That result is a check of the implementation. To test its
sensitivity, [challenge the same rows](screen_challenge.py) using four
additional keys derived from the planned position and permutation
number. The keys do not depend on the proposal address or the score.

| Population | Primary, ≥3 of 4 | Confirmed, ≥3 of 4 | Confirmed at least once | Confirmed per split, mean | Two-level regression, ≥3 of 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 269 | 247 | 418 | 292.00 | 52 |
| Screened | 27 | 16 | 106 | 41.50 | 0 |
| Shortened archive | 4 | 1 | 28 | 9.25 | 5 |

The first four columns use 3,334 binary tables. The last uses 3,333
regressions. A primary flag requires a useful single column on both
initial slices at the 0.8 reduction threshold. For confirmation, freeze
the rule and prior from the first fit. Require at least 0.8 again on
the third disjoint part. A control permutes the third-part labels.
[All permutation counts](permutations.csv) retain zeros and the number
of tables with exactly one through four flags. No shuffled control
reached the threshold. In particular, 16 / 3,334 is about 0.48%, still
above the 1 / 3,334 archive result. Repeated permutations of one
support are correlated. They supply neither four independent datasets
nor a held-out evaluation of the learner.

See the [prospective sample](robustness.md) for a separate address range.
