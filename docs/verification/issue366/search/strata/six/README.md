# Nine-wide candidate passes the first six reserved CPU references

**GO for the six-reference CPU screen.** The [decision](reduced-decision-34.json)
uses three independent inventories, each compared with two fresh
synthetic references. The 32-reference comparison includes these six.
The early file's full decision covers only three of 16 planned inventories.
Keep the larger result separate. This screen grants no learner, spending
or production approval.

The [frozen recipe](../reduced-lock.json) has SHA-256
`037d2309a974b92a810a258d5e4b4c46df8db234703420ec949902845d6522c4`.
It was one of 432 feasible settings in [the final development grid](../crossfit.md).
It keeps 504 unchanged responses, 96 augmented graph responses and
408 other responses. The nine wide, three narrow, three masked and
six skewed reservations are included in those totals. Each delivery
contains 654 classification and 354 regression examples.

| Inventory | Proposed | Accepted | Delivered | ExtraTrees / 824 | Weak / 824 | Upstream median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 1,200 | 1,195 | 1,008 | 821 | 3 | 0.221 s |
| 33 | 1,200 | 1,194 | 1,008 | 822 | 3 | 0.178 s |
| 34 | 1,200 | 1,195 | 1,008 | 821 | 5 | 0.219 s |

| Worst coverage | Primary | Tenth percentile | Floor |
| --- | ---: | ---: | ---: |
| Classification | 87.36% | 86.43% | 85% |
| Regression | 83.70% | 83.01% | 80% |

The [direct recount](direct-six.csv) contains all 240 hit counts from
six references, two tasks and 20 matched subsamples. A second calculation
uses complete pairwise distances instead of the search tree. It checks
the same input ledgers and the same subsampling seeds. This independently
checks the distance computation, not the underlying generator.

| Mean feature or metadata matches | Nine-wide | Native |
| --- | ---: | ---: |
| Local classification / 17 | 11.0933 | 9.7950 |
| Local regression / 3 | 1.1467 | 0.8717 |
| CC18 classification / 72 | 43.94 | 41 |
| TabArena classification / 38 | 31.205 | 29 |
| TabArena regression / 13 | 11 | 11 |
| OpenML classification / 394 | 229.35 | 222 |
| OpenML regression / 103 | 75 | 75 |
| BeyondArena classification / 98 | 34.41 | 30 |
| BeyondArena regression / 44 | 20 | 20 |

California housing gained 11.17 hits per 100 subsamples and house
prices gained 16.33. Public catalog matches use width and missingness
or class count. The local feature panel is reused across inventories.
Neither measure proves generalization to real predictive tasks.
The median interaction gain on 384 sampled classification and 192
regression deliveries was 3.83 and 1.03 percentage points respectively.
Only two of 1,062 delivered regression tasks met the hard-regression
criterion. Two inventories had none.

Timing covers pinned upstream generation alone. Routing, filtering
and selection need separate accounting. The [reconstructed I2 result](../../../summary.json)
of 4.243 seconds exceeds the 0.75 second target. A production profile
and end-to-end throughput still require independent verification.

Follow the [replay](../crossfit.md) through block 34 and then run

```bash
python "$S/shape_decision.py" --reduced "$O" "$O/reduced-decision-34.json"
python "$S/direct_coverage.py" "$O" "$O/direct-six.csv" --last 34
```

The six-reference archive contains 957 evidence files plus the manifest
and README. Its SHA-256 is
`8de0e2ad8db95c57e25ee577412735ee4f2f7ef7676ec059f266db97907fdc88`.
