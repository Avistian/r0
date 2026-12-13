# Can width and class coverage improve at a fixed draw budget?

**[GO on the full paired CPU screen](paired-results/README.md).**
Both schedules passed all 32 new references. Their first six had a
local classification shortfall. The [earlier full comparison](confirmation/README.md)
remains HOLD after a classification coverage miss. See the [paired design](paired.md).

[The nine-wide recipe passed the first six reserved CPU references](six/README.md).
[Fresh single-worker replay](six/replay/README.md) reproduced all three inventories.

**Production remains HOLD.** Candidate 6 stays available as the fallback. The single-budget
test below and the pooled tests measure different resource envelopes.
Neither establishes I2 speed, public recipe availability, a learner
improvement or a production setup.

[Development results](development.md) · [Replay the experiments](run.md) · [Earlier width pilot](../shapes/README.md)

## Experiments

| Comparison | Proposed | What varies |
| --- | ---: | --- |
| Original shape screen | 2,400 | Counts reserved for wide, narrow, masked and skewed inputs |
| Weighted classification | 2,400 | Cross 13 previously shortlisted rankings with 432 shape rules |
| Wide class groups | 2,400 | Change the class count in three active width bands while holding the source arrays fixed |
| Context routing | 1,200 | Assign response laws within one fixed inventory before applying the task filter |

The initial shape experiments deliver 672 classification and 336 regression tasks.
The later balanced, nine-wide and paired schedules deliver 654 and 354.
It includes 504 unchanged graph responses, 96 modified graph responses
and 408 responses from other mechanisms. These counts describe the
response law. The supplemental input arrays still originate from the
pinned upstream generator. A new response on an upstream array cannot
establish an independent non-SCM input distribution.

The first two screens rank policies on synthetic reference coverage.
For each task, take the lower of the primary score and the tenth
percentile across 20 deterministic resamples. Subtract 0.85 for
classification or 0.80 for regression. The smaller margin determines
whether the reference passes. Prefer more passing references, then
the best worst margin and then the best mean margin. Require nonzero
reservations for all four supplements. Keep the two locks separate.

The wide class experiment keeps the earlier 60 / 9 / 12 / 12 pilot.
Within each active width band above 64, schedule the first ten
classification proposals as binary and the next eight with three
classes, in address order. Remaining proposals use the previous class
law. The schedule precedes filtering. Class counts on the wide
supplement therefore deviate from the uniform 2–10 reference law.
The paired report counts identical source addresses in the two
deliveries because a filter rejection can change which addresses
survive. This is a fixed exploratory comparison.

## Single-budget challenger

Each inventory uses the first 1,080 ordinary sources from the first
proposal block, 60 wide sources and 60 shape sources. No retry or
extra source enters that inventory. Two reference panels share this
one delivery. Upstream generation costs apply to every draw.

On the ordinary sources, fit 16 ExtraTrees on the first 410 context
rows and measure improvement over a constant on the next 204. Route
the top 328 classification and 245 regression scores to unchanged
responses. Fill the remaining graph quota with modified classification
responses, then rotate six other families within each task. The total
graph proposal count is 720 including the wide supplement. Routing
does not inspect query rows. Retain the cost of fitting the routing
models separately from the downstream diagnostics.

The grid crosses 108 minimum shape reservations, six allocations of
unchanged responses between tasks, 13 classification rankings and five
regression neighborhood sizes. These yield at most 42,120 combinations.
Unreserved slots can also receive supplements. An infeasible quota
excludes that setting. Only pair tasks with identical reservations and
allocations. Rank by the same synthetic margins on the same references.
The search never pairs the strongest score for one task with an
incompatible allocation for the other.

## First inventory

Among 35,100 feasible combinations, 990 cleared both reference panels.
The leading development policy reserved at least 6 wide, 6 narrow,
12 masked and 18 skewed examples. It used 304 unchanged classification
responses, ranking 8174 and 32 regression neighbors. The other
200 unchanged responses were regression. The full probe retained
1,189 of 1,200 proposals, including 795 of 800 classification draws.
Seven classification proposals were weak. The chosen policy delivered
1,008 tasks. Source hashes were recomputed for the 1,200 raw arrays.

| Lower of the two panel scores | Classification | Regression |
| --- | ---: | ---: |
| Primary | 0.864504 | 0.844237 |
| Lower tenth | 0.856488 | 0.837695 |

The routing pass took 53.29 seconds on a shared CPU host including
source reads. This is separate from upstream generation, supplemental
probes and scoring. A single development inventory cannot show that
the policy transfers to fresh draws.

## Wide class diagnostic and follow-up

Both references on the first inventory show **33.97 of 38** TabArena
classification metadata matches after the change, up from 29.00.
All 1,008 addresses were shared between the two deliveries. The number
is an average over 100 matched subsamples requiring at least five
examples per cell. It measures width and class support. It says nothing
about prediction accuracy or actual TabArena feature values.

The 20 local feature tables give a different result. Average classification
matches were 10.46 of 17 versus native 10.405 and candidate 6 at 10.965.
Regression averaged 1.255 of 3 versus native 1.315 and candidate 6 at 1.32.
The second reference lost classification support against both controls.
Review [the paired comparison](first-pair.json), [the proposal and
delivery counts](first-strata.json) and the [first](37200-refined.json)
and [second](37210-refined.json) metadata reports.

After eight development references only 40 of 432 original shape
settings still passed all synthetic coverage checks. The original
60-wide pilot missed one by 1.14 percentage points. Among the 234
weighted variants with 60 wide slots and all three other supplements,
11 cleared those eight references. This motivated one additional
exploratory comparison. It uses the modified class schedule with 48 or
60 wide slots, positive reservations for each other supplement and
all 13 rankings. It recomputes classification coverage and reuses the
unchanged regression scores at matching reservations. The rankings
use only synthetic development scores. The earlier real-table
diagnostics informed the design, so the real panels remain descriptive.

## Ranking with prior synthetic inputs

The next experiment estimates which parts of synthetic support are still
poorly represented after each selection. It uses the anchor and baseline
inputs from four earlier synthetic inventories (37110 through 37140).
Restrict each task to accepted proposals. For each of these eight
historical panels separately, scale the eight descriptors with the
existing standard deviation floors and compute the third-neighbor
radius excluding self. Historical source hashes must be disjoint from
the entire new inventory, including supplements and both references.

For distance divided by radius `d` and multiplier `w`, use
`clip(2.5 × (1.2 − d/w), 0, 1)` as the contribution to a historical
point. Pick the eligible task with the largest sum of contributions
weighted by residuals. Residuals start at one. After each selection,
multiply each residual by one minus the contribution times a decay
factor. Enforce the remaining role quotas after reserving the supplements.
This rule ranks ordinary proposals. Supplements consume quota but do
not reduce the initial residuals. Source identities and the reference
ledger hashes travel with the comparison.

Cross three radius multipliers (0.9, 1, 1.12) and two decay factors
(0.5, 0.85) with a control using the original ranking. Select the
two task rules independently within each of six shared shape settings,
then score their 294 joint combinations on matched panels. Retain the
same coverage floors and tie breaking. These references add a one-time
preparation cost. They must be versioned for any future implementation.

The development pilot is fixed at 48 wide, 9 narrow, 12 masked and
12 skewed slots, using (0.9, 0.5) for classification and (1.12, 0.85)
for regression. It was identified on the first eight references.
The reserved comparison uses the full development lock, which may
pick a different policy. Only the reserved comparison can supply new
confirmation evidence. Interaction probes sample 128 classification
and 64 regression deliveries per inventory, reconstruct the wide and
other supplemental tasks and compare held-out prediction with and
without pairwise products. The probe never ranks candidates.

## Single inventory with historical ranking

A second 1,200-draw schedule keeps the 1,080 context-routed ordinary
tasks. It adds 72 ordinary proposals and reduces the supplements to 24
wide and 24 shaped proposals. To reproduce the 72 addresses, take the
last 120 scheduled slots of the first ordinary proposal block. Within
classification keep the first 12 graph and 36 other scheduled slots by
address. Within regression keep the first six graph and 18 other slots.
This rule precedes acceptance. It uses no features of the unused slots.
The experiment reuses existing ledgers and counts the 1,200 distinct
scheduled draws. It is not a measured live generation pipeline.

This leaves 800 classification and 400 regression proposals. Within
each task evaluate the six historical ranking rules. For regression,
also test a variant that starts a historical point at triple weight
if either its skew or its tail statistic exceeds the historical 90th
percentile for that coordinate. The extra weight is applied once even
if both coordinates exceed their thresholds. Reserve 12 or 18 wide
examples, three narrow and three or six each of masked and skewed.
Allocate 280, 296 or 312 unchanged classification tasks, subject to
availability. Keep the 1,008 total and the original role shares.

## Task split sensitivity

One further experiment changes the task split, keeping 1,200 scheduled
sources, 720 graph proposals, 1,008 delivered tasks and the same three
response-role totals. It is a distinct policy. Its 824 classification
and 376 regression proposals yield 654 classification and 354 regression
deliveries when feasible. Evaluate the 90% ExtraTrees and 3% weak
thresholds on all 824 classification proposals. This requires at least
742 ExtraTrees passes and at most 24 weak draws. The original 800/400
experiments retain their own denominators.

Keep the 1,080 routed ordinary proposals and both 24-source supplements.
The additional 72 proposals are all classification, drawn from the
second ordinary proposal schedule in address order. Use requested
widths 16 and 32, taking the first 18 graph and 54 other slots. The
additional slots use the earlier breadth response rule. Hold the
reservations at three each for narrow, masked and skewed and try 12
or 18 wide. Try 264, 268 and 272 unchanged classification responses.
A development attempt with only 12 shaped proposals could not supply
all three supplements on inventories 2, 5 and 10. That attempt was
stopped before any lock. No rejected tasks from that attempt were
refilled.

## Balanced requested widths

The final sensitivity analysis keeps the 824/376 proposal and 654/354
delivery split. It fixes 198 classification and 90 regression slots
in each nominal width of 8, 16, 32 and 64 before any quality probe.
The two task-specific permutations use seeds (37208, inventory)
and (37209, inventory). The assigned ordinary addresses come from
the two proposal ranges. Neither anchor nor baseline addresses
are eligible. Only the assigned 1,152 ordinary draws enter context
routing. Another 24 wide and 24 shaped draws are scheduled up front.
Observed active widths may be smaller. This new schedule is evaluated
separately because the earlier task split missed one development
reference. An exploratory proxy compared 13 width allocations on
development classification inputs without enforcing quotas. The equal
split had the best worst margin among the tied leaders. Only full
replay with routing, quotas, rejection and regression counts as evidence.
