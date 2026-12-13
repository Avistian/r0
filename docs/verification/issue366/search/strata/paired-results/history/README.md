# Three candidates for the #367 learner comparison

Test **History alongside Revised split and Nine-wide**. Keep the native
and equal-weight controls. History gives the strongest synthetic and
catalog coverage here. Its relative learner value remains unknown and
the present model cannot consume its widest tasks.

## Matched measurement on blocks 48–63

| Measure | Revised split | Nine-wide | History |
| --- | ---: | ---: | ---: |
| Proposals per inventory | 1,200 | 1,200 | 2,400 |
| Classification / regression deliveries | 654 / 354 | 654 / 354 | 672 / 336 |
| Assigned references passing | 32/32 | 32/32 | 32/32 |
| Minimum classification | 85.42% | 85.69% | 88.12% |
| Minimum regression | 81.19% | 81.52% | 87.13% |
| Every inventory × every reference | 493/512 | 496/512 | 512/512 |
| OpenML classification / 394 | 230.40 | 230.47 | 286.93 |
| OpenML regression / 103 | 75.00 | 75.00 | 91.84 |
| CC18 / 72 | 44.11 | 44.12 | 53.99 |
| TabArena / 51 | 42.27 | 42.27 | 45.95 |
| BeyondArena classification / 98 | 34.58 | 34.59 | 40.00 |
| BeyondArena regression / 44 | 20.00 | 20.00 | 23.45 |
| Local classification / 17 | 10.864 | 10.861 | 11.096 |
| Local regression / 3 | 1.102 | 1.073 | 0.884 |
| Recorded work including routing | 1.00× | 1.00× | 2.09× |

[Matched scores](summary.csv) · [Individual references](panels.csv) ·
[Inventory checks](inventories.csv) · [CPU accounting](costs.md) ·
[Crossed paired controls](https://github.com/Avistian/r0/blob/2393dc4fe8fedcc0b739fd9b5b412497b074a667/docs/verification/issue366/search/strata/paired-results/public/feasible/README.md)

Catalog numbers are mean supported memberships across repeated subsamples.
TabArena sums 38 classification and 13 regression memberships. The local
comparison uses feature descriptors. History trails both alternatives on
local regression and falls slightly below native's 0.890. These are the
original 20 common feature tables. The 25-table check below includes History. None of these measures is predictive accuracy.

All three reuse 16 inventories and 32 references. The 512 pairings are
dependent. The direct recount applies both point and tenth-percentile
floors of 85% and 80% with the same matched sample sizes and 20 seeds.
It verifies the assigned comparisons against the earlier method. The
crossed minima for History are 85.88% and 83.12%, with q10 minima of
85.78% and 82.74%. Each cross file covers one inventory. All native and
candidate 6 controls matched their previously published panel values.
History passed at least 1,587/1,600 classification filters per block,
with at most 16 weak proposals. It delivered 152 hard regressions across
5,376 delivered regressions.

## Preserve the exact arm

The [earlier comparison](../../confirmation/matched.csv) gave History
32/32 on blocks 32–47, 45.93/51 on TabArena and 286.89/394 and
91.34/103 on OpenML. Its [full historical decision](../../confirmation/decisions.csv)
remains HOLD on volume and regression. The new comparison keeps its
original lock, 48 wide, 15 narrow, 12 masked and 24 skewed reservations,
and the two synthetic ranking choices. Incidental narrow tables may add
to the reserved count. Every delivery contains 504 native, 96 augmented
and 408 alternative responses. The [arm record](arms.json) preserves
the historical decision and exploratory status. Use [the ledger index](ledgers.csv)
for verification.

The [first pair](receipts.csv) occupied 754,968,445 bytes. [Source recovery](recovery.json)
replayed all 2,016 tasks including the eight pending at cursor 1,000.
Of these, 1,986 packed on CPU under the 256-feature configuration and 30
were refused. Across all blocks 240 of 16,128 exceed 256, with a maximum
of 512. **Exact History training is HOLD pending a qualified 512-feature
learner.** Use the same supported configuration for all three arms. Keep
the original shape exposure visible and compare matched common support
separately. Never silently truncate columns or omit refused tables.

Use equal consumed query budgets and account for different task counts.
Report preparation work, storage, accelerator time and total cost separately.
The CPU timers alone cannot establish that the incremental work is cheap
relative to training. Keep the reference controls and spending gates in #367.

## Reproduce

Use the [paired replay setup](../../paired.md) with existing synthetic banks,
the original history-lock.json, cached metadata and local tables. The
extension needs unused history48 through history63 paths. The report
accepts existing results and writes a new directory.

```bash
python "$S/history_extension.py" "$O" "$W" "${audit_inputs[@]}"
python "$S/history_compare.py" "$O" "$W" "$O/history-compare"
```

The verified reviewer archive `r0-366-history-c809f196.zip` contains
the 16 ledgers, policies, raw reports and recovery evidence. SHA-256
is `c809f196730d8969aab8d73ebeee779e32437a8c64c0d4362a5c27b19166010f`.
Extract into a new directory and set HISTORY to that directory. Use
[the updated exporter](https://github.com/Avistian/r0/pull/387) with the
original synthetic banks. The archive excludes arrays.

```bash
python "$S/open_transport.py" "$O" "$W" "$HISTORY" "$O/history-pair" --first 48 --workers 3
```

## Expanded feature check

Using the same [25 cached tables](https://github.com/Avistian/r0/pull/385)
keeps the direction of both differences. History matched 12.500 of 20
classification tables versus 12.236 for revised split, 12.237 for
nine-wide and 11.953 for native. On regression it matched 1.979 of five
versus 2.280, 2.245 and 2.005. The separate 128-column stress table had
zero matches across every arm.

[Expanded means](local-summary.csv) · [Classification](local-classification.csv)
· [Regression](local-regression.csv)

Use the local inputs and completed output from #385, with its scripts
on the import path. LOCAL is the directory containing panels.csv. The
audit reconciles native counts and matched sample sizes, then checks
each added table via a separate dense-distance calculation.

```bash
python "$S/history_local.py" "$O" "$W" "$SK" "$PL" "$LAB" "$LOCAL" "$O/history-local"
```
