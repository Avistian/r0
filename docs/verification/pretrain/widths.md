# Is 256 a useful training cap?

**Keep 512.** The 40M plan would save about $8–10 with a strict cap.
Even the lower estimate leaves the 45M and 50M reservation sums above
$1,250. A 256-feature limit would remove every widest training example.
The quality effect is unknown. All 48 #367 development datasets fit under
256 predictors by design. Only two have more than 128, and the maximum
is 212. That panel cannot test generalization at 257–512 features.

## Change one variable

Start from every batch in the committed plan. Replace only widths above
256 by 256. Preserve rows, task assignments, slot order and all existing
microbatches unless a new checkpoint rule requires a smaller batch.
Re-run the activation planner and split those groups. Do not regenerate
random labels or fit new predictor distributions. This is a paired cost
sensitivity for the existing shapes. It deliberately omits any speedup
from easier generation and any effect of re-fitting a truncated size law.

| Total | Affected tables | Extra microbatches | Fewer cells | Fewer model FLOPs | 512 USD | 256 + anchors USD | Hard 256 USD |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [40M](width-40.json) | 266,115 | 336 | 4.78% | 1.85% | 987.09 | 980.11 | 977.30–979.01 |
| [45M](width-45.json) | 300,555 | 349 | 4.76% | 1.84% | 1,111.95 | 1,104.15 | 1,101.36–1,103.04 |
| [50M](width-50.json) | 333,197 | 420 | 4.73% | 1.82% | 1,236.19 | 1,227.43 | 1,224.67–1,226.33 |

The middle price column retains the 200 examples at 60k × 512. Both hard
cap scenarios keep the same 60k rows and remove those last 256 features.
There is no corresponding A100 measurement for 60k × 256. One estimate
uses the ordinary C timing model. The other scales the dedicated 60k × 512
measurement by the ratio of scheduled FLOPs. This range describes
assumptions about unmeasured shapes. The reservation sums at 256 for 40M, 45M and
50M respectively start at $1,178.50, $1,328.64 and $1,476.80.

## Why the answer depends on height

The model still attends across rows when width falls. The planner can
also trade some of the freed memory for less activation recomputation.
Expected peak VRAM therefore need not fall by half. Figures below use the
same paper-profile FLOP convention and two classification tables per
regression table. Only use these for planning.

| Rows | 512 batch | 256 batch | 512 predicted GiB | 256 predicted GiB | Training TFLOPs per table, 512 → 256 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 2 | 4 | 67.13 | 68.74 | 15.63 → 7.77 |
| 25,000 | 2 | 2 | 68.58 | 68.77 | 123.39 → 75.91 |
| 60,000 | 2 | 2 | 70.53 | 68.31 | 427.19 → 312.45 |

The 50% reduction in model work for a single very wide 4k table applies
to a small fraction of a campaign. For 60k rows, the reduction is 27%.
A hard cap touches roughly 0.67% of scheduled tables across all three
totals. The more promising cost levers are the number of tables, the
shape distribution of the bulk of A and joint producer / learner speed.

## Reproduce

After [building the three plans](runbook.md), run

```bash
for m in 40 45 50
do
  python docs/verification/pretrain/widths.py --tables "${m}000000" \
    --schedule "$work/plan-${m}000000" --jobs 4 > "$work/width-$m.json"
  cmp "$work/width-$m.json" "docs/verification/pretrain/width-$m.json"
done
python docs/verification/pretrain/boundaries.py
```

[The descriptor file](../issue366/search/robust/tabarena.csv) supplies
predictor counts. Follow the [development selection](../../../src/r0/modules/comparison/lib/arena.py)
and keep rows with at most 256 predictors. No real examples are used
in the schedule, cost calculation or training code.
