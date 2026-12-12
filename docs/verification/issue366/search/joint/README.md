# How far can candidate 6 improve at fixed delivery shares?

**Retain candidate 6 as the fallback during confirmation.** Every policy
delivers 672 classifications and 336 regressions. Across both tasks the
counts are 504 unchanged graph responses, 96 curved graph responses and
408 from six other response families. The inputs share an upstream graph
source. These measurements do not establish learner transfer.

[Replay](run.md) · [Classification policies](clf.json) ·
[Regression policies](reg.json) · [Family counts 0–511](quotas-0.csv) · [512–1023](quotas-512.csv)

## Development screens

| Task | Policies | Reused panels | Cleared coverage | Best minimum |
|---|---:|---:|---:|---:|
| Classification | 8,193 | 18 | 28 | 85.42% |
| Regression | 76,800 | 6 | 76,755 | 87.67% |

The minimum covers both primary coverage and the lower tenth over 20
matched subsamples, on every panel. Classification policy 4374 improved
on the control's 85.06% by 0.36 percentage points. Neither pass count
estimates the probability that a new inventory clears both floors.

Classification settings cover a scrambled Sobol sequence plus the control.
The first field is the neighborhood size for context density ranking.
Divide rank by each applicable multiplier in order. The conditions are
numeric only, width 17–32, width above 32, categorical fraction at least
0.5, rank below 0.65, correlation at least 0.3 and wide with categoricals.
Retain 280 original, 96 curved and 296 other responses. The shortlist
keeps the control and leaders by minimum, mean, probe support and a
weighted combination. See [the ranking code](../../../../../scripts/mixture366/joint_rank.py).

Regression crosses 1,024 family allocations, five feature rules, five
noise rates and three neighborhood sizes. The first quota is a pilot
and the rest use a scrambled Sobol sequence subject to the 112 remaining
slots after 224 graph tasks. Among seven shortlisted response policies,
keep leaders in coverage, probe support, useful count, fewest near pairs
and a weighted combination. Require at least one hard example per inventory.
With the pilot this produces 36 labels for 35 distinct regression recipes.
The four development numbers in reg.json are minimum coverage, mean probe
support, mean near pairs and mean in-range count. The pilot has no such field.

## Selection and validation

The next 12 development inventories compare the 13 classification choices
with regression held fixed and the 36 regression entries with classification
held fixed. The control participates in both decisions. Classification
prioritizes the number of passing inventories, then worst and average
coverage followed by probe support. Regression prioritizes pass count,
retaining hard examples and limiting average probe loss to 0.005, then
a weighted score. These are selection preferences. Report failed gates
even if a policy leads.

Freeze the balanced pair, a diversity variant, the winning regression
with the original classifier and the pilot. Compare with the control
on up to 36 reserved inventories. Some entries can coincide. A comparison
with the original classifier isolates regression changes. The primary
comparison is balanced versus control. Preserve the alternatives as
exploratory results. External measurements never enter these decisions.

## What the confirmation can establish

The primary outcome is passing both references in one inventory. This
requires primary and lower-tenth coverage of at least 0.85 and 0.80,
at least 90% classification acceptance and at most 3% weak classifications
before filtering. Fixed shares and delivery counts are checked separately.

The analysis emits a probability bound only after all 36 reserved
inventories finish. For k passes, solve P(X ≥ k) = 0.05 for the binomial
probability, with zero as the bound if no inventory passes. A perfect
36/36 would give a one-sided 95% lower bound of 92.0%. This interpretation
assumes independent, identically distributed inventory outcomes under
the fixed generator and seed design. Unique hashes alone do not prove
that assumption. Each policy bound is marginal. Comparing balanced with
control, also report each direction of discordance and the exact one-sided
binomial tail under equal odds among discordant inventories. The alternatives
are exploratory. A high absolute pass rate can coexist with no improvement.

## Open-data frontiers

The full screens use five classification dimensions and four regression
dimensions. They cover OpenML, BeyondArena, TabArena, local context features
and classification-only CC18. Local denominators are 14 and 3. Metadata
counts are separate from row-level context matches. These populations
overlap. Do not sum them into one dataset count.

Preserve all ties on the Pareto frontier, both by mean and by worst panel,
with and without the task coverage floor. Each task has its own fixed
budget and its external coordinates depend only on that task. Thus the
Cartesian product of the two frontiers gives the joint frontier for those
coordinates. This follows because an improvement on either side can be
substituted independently, and any joint improvement must improve at
least one side without reducing the other. The two screens use different
panel sets. This factorization does not measure joint performance on
fresh tasks or after learner training.

[All 28 passing classification policies](classification-passing.csv) ·
[Full classification board digest](classification.json)

Nine passing policies were on the mean frontier and ten on the
worst-panel frontier. Across all settings those counts were 228 and 84.
The control matched the earlier nominal, lower-tenth, probe and five
external measurements on all 18 development panels.

| Mean matched profiles | Candidate 6 | Best among passing classifiers |
|---|---:|---:|
| OpenML / 394 | 276.863 | 276.863 |
| CC18 / 72 | 47.327 | 47.344 |
| BeyondArena / 98 | 39.330 | 39.334 |
| TabArena / 38 | 28.998 | 29.080 |
| Local feature matches / 14 | 8.981 | 9.018 |

The last column takes independent maxima. The averages include matched
subsampling and differ from the earlier four-panel confirmation scores.
These changes do not demonstrate better predictive performance.

[Pairwise feature interaction diagnostic](interactions.md)
