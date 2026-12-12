# How much diversity survives selection?

Use two previously confirmed inventories, each with 2,400 proposals, retaining
all refusals. The [first](review/36840) and [second](review/36860) reports
distinguish proposals, accepted tasks and actual deliveries. Each pair of
numbers below describes those two inventories, in order.

| Plan | Deliveries per inventory | Structural cells | Probe clusters | Collision-effective clusters | Members in mixed-family clusters |
|---|---:|---:|---:|---:|---:|
| Incumbent | 1,008 | 641 / 649 | 578 / 565 | 285 / 265 | 434 / 455 |
| Behavior | 1,008 | 731 / 726 | 591 / 581 | 252 / 275 | 438 / 467 |
| Volume | 1,296 | 865 / 855 | 736 / 742 | 277 / 353 | 595 / 620 |
| Breadth | 1,008 | 745 / 743 | 582 / 584 | 212 / 279 | 427 / 466 |

Breadth raised structural occupancy substantially. Predictive behavior gained
only 4 and 19 clusters at equal size. Concentration worsened in the first
inventory. The largest cluster held 46 tasks, or 4.56%. Inspect
[quadratic 75831 and native graph 75843](review/36840/breadth-cards.json).
Both are highly predictable regressions. All four probe scores differ by
at most 0.05. The same cards include rejected and reserved examples.

Structure uses recorded family, task, requested width, response operation,
missingness, categorical fraction thirds, effective-rank quarters, active
width bin and class count. The native source does not expose a full hidden
graph or noise trace. A structural cell cannot establish independent
mechanisms. The seven response families also share upstream input generation.

Within each task type use complete linkage with maximum absolute distance on
four clipped probe scores. Every pair in a cluster must be within 0.05 on
every score. Vary this to 0.025 and 0.10. Report both exp(Shannon entropy)
and inverse sum of squared shares, the largest mass, top ten mass and
singletons. Discovery curves give the expected observed cells in uniform
samples without replacement from each fixed partition. They cannot estimate
unseen support at production scale. Mass files compare proposal, acceptance,
delivery and observed worker time shares by family, task and requested width.
Times include concurrent CPU load and exclude diagnostic model fitting.
Inspect [Breadth mass](review/36840/breadth-mass.csv) for the first inventory.

## Transfer split

Remove four complete cells before reranking. Reserve periodic regression at
32 requested predictors, soft-routing regression at 8, partition classification
at 16 and quadratic classification at 64. Every plan reserved 96 addresses
per inventory, split 8 / 44 / 24 / 20 respectively. Verified disjointness
by source hash, address and episode identity across the plans. See the
[first split](split/36840/counts.json) and [second](split/36860/counts.json).

The first attempt inherited old delivery flags after reselection and failed
the count check. Rebuilding flags from the new selection fixed the issue.
Breadth replaced 126 of 1,008 addresses on each inventory. Its minimum over
both primary and lower-tenth coverage was 86.30% / 86.16%. The held-out
tasks were previously seen by generator diagnostics. They can support a
future learner split, subject to exclusion across its entire training corpus.
No learner transfer score is claimed.

## Original response share

In Breadth the original response survived on 388 / 363 of 1,008 deliveries.
In the newer Useful comparison, the numbers were 397 / 364. A 52% graph
proposal weight includes augmented targets. Counting those as unchanged
would overstate the retained reference share.

The [quota search](core/plans.json) counts unchanged graph, augmented
graph and other families separately. With the Breadth response rules fixed,
cross global versus separate feature ranking, neighborhood sizes and task
quotas. Require at least 504 unchanged and at least 404 other-family tasks
per 1,008 deliveries. Of 11,304 combinations, 264 also cleared the six
development panels. The [23 settings](core-frontier.csv) on the passing
mean frontier cover all nine external dimensions. Each task key gives
neighborhood size, separate ranking flag, native quota and augmented quota.

| Rule | Original / augmented / other | Worst classification lower tenth, prior four | New four | New four with width slots |
|---|---:|---:|---:|---:|
| Margin | 504 / 80 / 424 | 84.98% | 85.03% | 84.68% |
| Probe behavior | 504 / 64 / 440 | 85.91% | 84.55% | 84.04% |
| Maximum original | 544 / 48 / 416 | 84.76% | 84.85% | 84.65% |

Each rule missed at least one group. No replacement for the production
source gate. The width extension reserves accepted width slots and charges
each to the corresponding response quota. These stress tests reuse
inventories after the original comparisons and remain exploratory.
