# Which mixture earned the extra training comparison?

**Train `g35-native-b1-h0-m6` as the challenger.** It led the
[synthetic search](matched-search.md) at .75672. All 72 recipes passed
the minimum conditions. This choice allocates one pair of training
runs. Only the [fixed comparison on development data](matched-plan.md)
can decide which training population to take forward.

The original randomization used whole-table digests, including reserved
synthetic rows. Read the [post-run audit](context-replication-plan.md)
before reusing the draw. The [archived revisions](archive-pins.md)
identify the exact generator, training and replay code.

We fixed all four training populations before reading the outcomes
from either of the new graph-only models. The
[decision record](recipe-catalog/sealed.json) has SHA-256
`85e8a6d27ebeb638f5df27b9c85ebafa9f2060d627891fecc5d037d17f458611`.
The ordered grid has SHA-256
`4309d3af49f8333cfac0400ccb637ee15cf3daa9f2e63c589d257516034bb90b`.
The [independent reader](matched_catalog.py) verified every eligibility
decision, score and distinct index in the [nine ledger parts](recipe-catalog).

## How to read the recipe

Use 35% new graphs. Favor broad inputs and use the moderate difficulty
setting. Assign an additional mask to a nominal 6% of eligible sources
before selection. Previously masked inputs remain available. A total of
381 selected tables have one of those extra masks and 1,098 selected
tables have missing values. The mask setting and the realized fraction
with missing values differ.

Allocate the remaining 65% in the nominal proportions 30% Native,
30% History, 30% Nine-wide and 10% Equal-weight. Largest-remainder
rounding within class counts gives the exact numbers below. The source
named Equal-weight is one of the older banks. The original control drew
one quarter of its tables from each older bank.

| Tables per 10,000 | Matched equal | Matched Native | History + Nine | Challenger |
|---|---:|---:|---:|---:|
| Original typed graphs | 3,499 | 3,499 | 3,499 | 2,168 |
| Additional mixed graphs | 360 | 360 | 360 | 265 |
| Additional rare binary graphs | 683 | 683 | 683 | 683 |
| Additional wide graphs | 458 | 458 | 458 | 384 |
| Native | 1,250 | 2,250 | 0 | 1,946 |
| History | 1,250 | 1,250 | 2,500 | 1,953 |
| Nine-wide | 1,250 | 1,250 | 2,500 | 1,952 |
| Equal-weight | 1,250 | 250 | 0 | 649 |

Compared with the challenger, there are 2,740 physical substitutions in
matched equal, 2,735 in matched Native and 3,002 in History + Nine. The
all-graph draw differs in 7,832 tables. A masked version of the same
source counts as the same underlying problem in these comparisons.

### What the learner can see

Each condition has 3,334 binary, 3,333 multiclass and 3,333 regression
tables. All use the same optimizer schedule, class counts, output order
and four disjoint views. These totals count physical tables. A table
is imbalanced here if there are at most 612 examples of the less frequent
class among the 3,072 labeled binary rows. Count the four 768-row supports
separately when measuring what reached the optimizer.

| Observation | Matched equal | Matched Native | History + Nine | Challenger |
|---|---:|---:|---:|---:|
| Mean width | 35.63 | 35.70 | 35.80 | 36.01 |
| At least one categorical input | 7,222 | 7,222 | 7,222 | 7,163 |
| Missing inputs | 1,872 | 1,872 | 1,879 | 1,098 |
| Width 2–4 | 420 | 413 | 417 | 408 |
| Width over 64 | 894 | 894 | 914 | 854 |
| Imbalanced binary | 1,633 | 1,632 | 1,611 | 1,726 |
| Simple on both one-split checks | 0 | 0 | 0 | 0 |
| Two-level regression | 0 | 0 | 0 | 0 |

## How sensitive was the choice?

| Rank | Configuration | Score |
|---|---|---:|
| 1 | 35% graphs, Native ratios, broad, moderate, 6% masking | .75672 |
| 2 | Same, with preference for harder tasks | .75350 |
| 3 | Same as first, with 50% graphs | .74898 |
| 4 | Same as first, with standard breadth | .74486 |
| 5 | Same as first, with 28% mask assignment | .74375 |

The margin of .00322 is a difference in the design score. It has no
direct interpretation as skill on real data. Giving all five terms
equal weight retained the leader. Omitting mean shape coverage favored
50% graphs. Omitting joint coverage favored the harder variation, and
omitting breadth favored standard breadth. Removing either behavior or
lower-decile coverage alone left the choice unchanged. The best
65%-graph configuration scored .73527. The winner lies on the lowest
graph-share boundary tested. This experiment provides no evidence
that the global optimum is 35%.

## Check the difficulty measurement again

The [third-sample audit](matched-stability.json) uses the last of three
disjoint 1,024-row samples within each table's labeled rows. Only the
first two contributed to the three-way difficulty comparison. Other
integrity and signal screens use the full labeled context. This last
measurement tests repeatability on the same table, with different rows.

| Population | Useful on both | Still useful | Hard on both | Still hard |
|---|---:|---:|---:|---:|
| All new graphs | 6,813 | 6,566 | 978 | 771 |
| Matched equal | 9,461 | 9,179 | 1,159 | 918 |
| Matched Native | 9,389 | 9,123 | 1,025 | 802 |
| History + Nine | 9,438 | 9,201 | 825 | 642 |
| Challenger | 9,581 | 9,322 | 913 | 713 |

On the 1,000 changed slots, matched Native increased the boosted-tree
loss reduction on average by .0401 relative to matched equal. On their
2,500 changed slots, History + Nine increased it by .1047. Exact matching
on task, class count and presence of categorical predictors still leaves
different task difficulties. A measured training effect belongs to the
entire selected population. It cannot be attributed to just the source
family or the fraction of categorical inputs.

## Training index fingerprints

| Condition | SHA-256 of the physical index |
|---|---|
| All new graphs | `30be5f66cda164ea59a89e94424989496c153d3ccfc8977e4e845d4dfd38f130` |
| Matched equal | `146d04df748a5e8088c9ba5b2892a8962405adc56ff19fa8d8880dd327e4508a` |
| Matched Native | `156f141dd039fab9d734958c13913c1150edc03aa1efb7d99ce6155125d28e38` |
| History + Nine | `ef7a4c8ec1e9f7ce92ade127c4891a95ab0aa2edeebf663c20198dffa0edb990` |
| Challenger | `8aa85cab356d8bd1f8dfea7c97be0b593fb126a4f4817e536be64c1c6aec01d3` |

The [original control](source-results.md) has two different physical
draws. The five corrected conditions use one fixed population per
condition with the two recorded orders. Retain both seeds and report
any interruptions with the training results.
