# Fresh supply after the block 64 refusal

The [prespecified check](plan.md) selected 4,032 tasks from 4,800 new
proposals. Both selectors made identical decisions on every address.
The original [block 64 refusal](../refusal64.json) still reproduces.
That leaves five of six fresh blocks filled by the original selector
across blocks 64–69. The opt-in rule was designed after observing block
64, so only 66–69 are independent of that change.

## Default preparation

`TrainingMixture()` resolves to the same pinned revised split as
`TrainingMixture("revised-split", core="official")`. All native feature
arrays must come from the verified operator-supplied graph generator.
The 720 graph proposals out of 1,200 include graph-augmented responses.
Per 1,008 deliveries, 504 responses are native, 96 graph-augmented and
408 from six other mechanisms. The complete inventory is required.
No failed block triggers replacement draws, a different core or
a silent switch to the feasible selector.

Use `TrainingMixture("control")` to replay the original equal-weight
48-family control. Named compact and diverse profiles still apply
temperature zero to eligible probability arrays before the context-only
ExtraTrees gate. The revised split has no such probability arrays.
It uses native labels or addressed responses with context-fitted
class boundaries. A conditional Bayes ceiling is unavailable for those
targets. Neither the old stochastic adapter nor archived runs change.

## Measurements

| Block | Accepted / 1,200 | Classification pass / 824 | Weak before gate / 824 | Hard delivered / 354 | Reference passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| [66](support-66.csv) | 1,191 | 820 | 7 | 0 | 32/32 |
| [67](support-67.csv) | 1,194 | 821 | 5 | 4 | 32/32 |
| [68](support-68.csv) | 1,197 | 822 | 2 | 1 | 32/32 |
| [69](support-69.csv) | 1,198 | 824 | 1 | 1 | 32/32 |

The [quality counts](quality.csv) use the same 32 historical references
for each fresh block. All 128 comparisons met both primary and tenth
percentile synthetic floors. These are dependent comparisons. Only
6 of 1,416 delivered regressions had GBDT lift below 0.15. Maximum
delivered width was 96. This check provides no evidence of capacity
at 192–512 active columns or learner transfer.

[Source times](summary.json) and [ranking times and ledger hashes](identity.csv)
refer to a shared CPU host. Source generation ran once per block with
ten workers. Original and feasible ranking ran separately with three
and ten workers respectively. The timers cannot isolate selector speed.
All 4,800 raw content hashes were distinct. Proposal order, acceptance
and delivery identities matched across the two runs.

| Feasible pair | Prepared bytes | Rank and publish seconds | CPU tasks packed, including resume |
| --- | ---: | ---: | ---: |
| [66–67](pair-66.json) | 589,494,493 | 197.49 | 2,016 |
| [68–69](pair-68.json) | 590,374,126 | 203.25 | 2,016 |

Each pair fit the 600 MiB ready-file cap. Reopening with two readers
instead of one after 1,000 acknowledgements and eight pending tasks
preserved ledger order. The timers exclude prior raw generation.
Only the feasible pairs were published. The two recipe digests differ
even when task IDs match. Never exchange their checkpoints.
This covers CPU input packing and source recovery only. Keep the
production decision on HOLD pending continuous supply, real-feature
coverage and matched learner evidence.

## Offline replay

Use the [existing environment](../README.md#reproduce) and fresh output
paths. The verifier accepts block numbers from 64 through the last full
range of unsigned 32-bit upstream seeds. It checks the library before
generating the first input. No external data or network access is needed.

```bash
for block in 66 67 68 69; do
  python "$S/verify_split_profile.py" "$RAW" "$LIB" "$OUT/block-$block" \
    --fresh-source "$UPSTREAM" --fresh-block "$block" --workers 10 --feasible-wide
done
for first in 66 68; do
  python "$S/prepare_public.py" "$RAW" "$LIB" "$OUT/pair-$first" \
    --first "$first" --workers 3 --feasible-wide
done
```

For the original selector, omit `--feasible-wide` and use separate fresh
directories. Compare both sets of CSV digests with [identity.csv](identity.csv).
The local archive `r0-366-supply-0280a402.zip` contains raw content hashes,
decision ledgers, quality checks, both schedules, recovery events and
`reconcile.py`. Its SHA-256 is
`0280a402570d0ac9630f6aa63a5f2dfde9e540f8777373a0fa3535f58f0e1b6c`.
Extract it and run `python3 reconcile.py` from its root to recount both
sequences without the source arrays.
