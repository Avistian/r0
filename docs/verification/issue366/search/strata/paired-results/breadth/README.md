# How much variety survives selection?

The split and nine-wide schedules are effectively tied on this measure.
Candidate 6 covers more distinct probe profiles at equal delivery size,
but uses twice as many proposals and missed four of 32 synthetic gates.

Each row averages 16 inventories, each clustered independently. The
[split](primary.csv), [nine-wide](nine.csv) and [candidate 6](control.csv)
files include counts at every stage. Here control means candidate 6,
not the original equal-weight generator.

| Schedule and stage | Tasks | Structural cells | Clusters at .025 | At .05 | At .10 | Effective count at .05 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Split proposed | 1200 | 780.44 | 967.69 | 669.75 | 347.56 | 465.63 |
| Split accepted | 1195.38 | 777.88 | 963.50 | 665.94 | 344.75 | 462.73 |
| Split delivered | 1008 | 657.62 | 817.44 | 575.25 | 301.81 | 400.57 |
| Nine-wide delivered | 1008 | 657.00 | 817.50 | 575.44 | 302.00 | 401.26 |
| Candidate 6 delivered | 1008 | 686.88 | 837.81 | 600.19 | 314.25 | 449.90 |

Structural cells combine family, task, width, operation, missingness,
class count and bins of categorical share, rank and observed width.
Within each task type, complete linkage bounds the largest absolute gap
in four clipped probe scores. Effective count is exp(Shannon entropy).
At .05 the split's mean inverse collision probability is 153.88. About
441 delivered tasks per inventory share a cluster with another family.
Uniform sampling without replacement from these fixed clusters yields
87.41, 199.17, 352.42 and 572.45 expected clusters at 100, 250, 500
and 1,000 draws. No extrapolation to new generators is implied.

## Inspect block 48

[Cards](primary-cards.json) include graph-augmented 605760 and additive
656160. Both regression tasks landed in the same [delivered cluster](primary.json).
Their largest probe gap is 0.04064 on the linear model. This flags
similar behavior despite distinct source hashes. Draw 605856 was rejected
for a constant target. [Mass by cell](primary-mass.csv) separates all
three stages. Across all blocks, graph responses account for 11,520/19,200
proposals, 11,462/19,126 acceptances and 9,600/16,128 deliveries.
Their mean share of recorded generation plus postprocessing time is
57.81%. Some wide probes were regenerated during the audit. These
partial timers exclude routing and ranking. See [timings](../scaling/README.md)
for full preparation to a delivery ledger.

The four designated mechanism/task/width cells in effective.py average
34.56 deliveries per block. This labels available material after selection.
A fresh, isolated transfer experiment remains pending.

Run after [paired replay](../../paired.md) into a new directory.

```bash
python "$S/paired_breadth.py" "$O" "$W" "$O/paired-breadth"
```

The audit checks proposal identities, acceptance, delivery and counts per
family and task before clustering. Block 48 examples come from block48/.
