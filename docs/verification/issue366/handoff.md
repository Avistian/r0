# Which recipe should the learner comparison use?

Use the **revised split** as the primary CPU candidate, with nine-wide
retained as the closest alternative. Both passed the same 32-reference
[paired screen](search/strata/paired-results/README.md). Their differences
are small. No learner comparison establishes a winner. **Production HOLD.**

For this candidate the feature source is the [pinned upstream CPU graph
generator](search/strata/paired-results/recipe.json). This choice makes
the measured recipe reproducible. It leaves the global default unchanged.
The reconstructed I2 median was 4.243 seconds, above its 0.75-second gate.
The two cores are not interchangeable.

## Acceptance review for #366

| Check | Decision and evidence |
| --- | --- |
| Source and composition | **PASS within documented scope.** The [source matrix](scope.md) and [manifest](manifest.json) distinguish official execution, partial reconstructions and unknown laws. The [four original profiles](README.md) keep their failures. |
| Conditional generation and review | **PASS for bounded checks.** Rebuild the [cards](cards.json) with the [offline procedure](run.md). Compact 0 passed, compact 1 failed, and control 32 hit the resource limit. Compact 8 and 16 had similar probe behavior. |
| Classification quality | **PASS on the paired proposals.** Across each set of 824 classification proposals, at least 819 passed ExtraTrees and at most nine were weak before filtering. The [inventory rows](search/strata/paired-results/inventories.csv) keep filtering separate from selection. Native responses retain their own law. |
| Composition | **PASS for response counts.** The [breadth audit](search/strata/paired-results/breadth/README.md) gives graph shares of 11,520/19,200 proposed, 11,462/19,126 accepted (59.93%) and 9,600/16,128 delivered (59.52%). The six other mechanisms replace responses on upstream features. |
| Synthetic support | **PASS on blocks 48–63.** Minimum classification and regression coverage reached 85.42% and 81.19%. Each inventory delivered 1,008 tasks from 1,200 proposals. The original profiles and earlier six-reference HOLD remain visible. |
| Variety and transfer | **HOLD for generalization.** At distance .05, a mean 575.25 probe clusters survived delivery. Graph 605760 and additive 656160 share one. The [reserved-cell experiment](https://github.com/Avistian/r0/pull/384) passed 30 of 32 synthetic screens after replacements. Only 19 of 5,664 delivered regressions were [hard](search/strata/paired-results/regression.md). |
| Feature realism | **HOLD.** Each paired inventory delivered nine tasks above 64 active features. The [25-table audit](https://github.com/Avistian/r0/pull/385) gained 0.283 classification and 0.275 regression matches over native. Both intervals include zero. Full CC18 and TabArena feature audits remain unmeasured. [Catalog support](search/strata/paired-results/catalog/README.md) uses overlapping metadata groups. |
| Public recipe | **PASS for frozen replay.** The [public inventory](search/strata/paired-results/public/README.md) reproduced every selection. **HOLD for continuous supply.** [Block 64](search/strata/paired-results/public/refusal64.json) lacked one ordinary native regression. Block 65 delivered 1,008. Together they yielded one selectable block from two attempts and no complete fresh pair. Count the whole refusal, including its preparation cost. Never replace a failed block silently. |
| Cost and recovery | **PASS for offline evidence only.** [Scaling](search/strata/paired-results/scaling/README.md) measures CPU preparation. [Prepared replay](https://github.com/Avistian/r0/pull/383) measures bounded storage and source acknowledgements. Neither establishes A100 consumption or billing. |

## Next experiments

For [#367](https://github.com/Avistian/r0/issues/367), compare native,
the old control and the primary on common support with matched training
budgets. Keep the [open-data leaders](https://github.com/Avistian/r0/pull/386)
as exploratory arms. Breadth improves OpenML metadata support while
requiring 2,400 proposals and failing three synthetic references. Account
for that cost separately. Keep real tables out of training and selection.

[#33](https://github.com/Avistian/r0/issues/33) measured the previous
workload. Its 5,615 MiB sampled maximum on an 80 GiB device does not
predict this recipe's capacity. [#352](https://github.com/Avistian/r0/issues/352)
owns the batch sweep, sustained delivery, prefill, full recovery, storage
and cost measurement on the selected workload. No run is authorized here.

[Six historical leaders](https://github.com/Avistian/r0/pull/387) also
have prepared pairs. Use their own matched blocks 32–47. Dense and Strata
lead OpenML classification and regression respectively on that panel.
The two budget groups retain all original HOLD decisions.

The portable CPU evidence bundle `r0-366-public-review-705e2605.zip`
contains the synthetic ranking library, 18 proposal ledgers, refusal
record and restart evidence. SHA-256 is
`705e26053c5e75e979606e937f4a3fa049159c8802e1e54f0ece4de51c60fa41`.
It excludes raw source arrays.

## Additional supply and pairing checks

The [opt-in wide reservation](search/strata/paired-results/public/feasible/README.md)
fills both diagnostic blocks without extra proposals. The 190-feature
episode fits the planned 256-feature configuration and exceeds the
128-feature reference limit. All historical selections stayed unchanged.
The original rule still refuses block 64. Use separate recipe and
checkpoint identities.

Crossing every inventory with every historical extension reference
gave 493/512 passes for the revised split and 496/512 for nine-wide.
The assigned paired screen remains 32/32 for each. **Uniform support
and sustained production supply remain HOLD.**

The separate supply review archive `r0-366-feasible-review-092c80f3.zip`
contains the crossed results, ledgers, refusal and CPU reader check.
Its SHA-256 is `092c80f31d9a8959799da247f721fad0416923a40a22357f264236733d6c7716`.
