# How much work can four disjoint draws save?

This is a local CPU experiment on eligible typed binary groups, with
**no saving applied to the training forecast**. The baseline for long
stages fits a new graph for every table. Reusing the same fitted
function changes the dependence between training examples. It needs a
quality check even if every input passes the same signal test.

## Matched procedure

1. Use the first block of the corrected CPU schedule. Form groups of
   at most four consecutive compatible slots at the same shape. A group
   must contain at least two slots to benefit. Rank the groups by the
   SHA-256 digest of a fixed experiment seed, shape seed, group ID and
   slot IDs. Take the first 48. No timing, refusal or admission outcome
   enters this ranking.
2. Run both methods on those exact slots and alternate the method that
   runs first. With one draw, check every attempt against the original
   trace, including the decision, reason, fitting size and balance cell.
   With up to four draws, reuse the fitted mechanism with fresh row
   noise, recheck every output, and retire a fit if a continuation fails.
3. Require the requested balance cell, out-of-bag admission, distinct
   prepared bytes and at most four draws from one fit. Keep failures in
   the measured interval. Count each fit once, then add all extra draws
   to recover the number of tables. The [runner](draw_check.py) saves
   its raw attempt ledger locally.
4. Sum process CPU seconds separately for the two methods, then divide.
   The [independent summary](draw_summary.py) verifies the matching and
   repeats that calculation omitting each group in turn. This sensitivity
   range is not a confidence interval. A group can contain several
   disjoint draws, so treating the tables as independent would be wrong.

## Stage B · up to 25,000 rows

[Matched measurements](draw-pairs-b.csv) include **145 training tables**
in each arm. The control used 145 fits. The candidate used 57 fits and
88 additional draws. There were 835 and 320 refusals respectively, with
five failed continuations included in the latter figure.

| Requested cell | Groups | Tables | Fresh CPU s | Four-draw CPU s | Reduction | Faster groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rare | 28 | 83 | 632.94 | 325.13 | 48.63% | 23 |
| Other | 20 | 62 | 247.36 | 54.55 | 77.95% | 18 |
| Combined | 48 | 145 | 880.30 | 379.68 | **56.87%** | 41 |

Dropping any single group gives a reduction between 55.49% and 60.19%.
The comparison excludes singletons, other sources, learner time, host
transfers, queueing and the cost of startup. It cannot be used as a
56.87% discount on an entire stage. The [schedule estimate](schedule-cost.md)
keeps the original one-fit-per-table policy in both long stages.
