# How many different rows does a training table supply?

The [first 384 graphs](typed-graph.md) had 45,413 queries with a labeled
feature vector already present in the same window. In the most extreme
case, regression slot 77 supplied only nine distinct feature vectors
among the 3,072 labeled rows. All 1,024 query targets could be read from
the matching labeled examples. This can happen when continuous features
are functions of a few discrete states. It also occurred in tables
requested with no categorical inputs.

There are two different risks. A table with just a few distinct rows can
teach a lookup strategy. A model can also see collisions from clipping
and category pooling. Only about 1% of the matches in this pilot arose
during preprocessing. Focus first on the diversity of the source rows.

## Follow-up decided before training on the larger draw

Use a separate training variant. Require at least half the labeled
feature vectors to be distinct, both across the 3,072-row support
(minimum 1,536) and within each of the four 768-row supports (minimum
384). Use the same support partition the learner will see. Class
stratification uses only context targets. Count exact whole vectors
in the original observed features, treating both signs of zero as equal.
Every retained column is observed. A category index identifies the same
string throughout a table.

This working threshold was chosen after examining the 384-table pilot.
It allows repeated examples, including small categorical vocabularies,
while excluding tables dominated by duplicates. In that pilot 48 of
384 supports fell below half. These tables accounted for 41,314 of
45,413 raw matches. The pilot informs the design. Its results cannot
independently confirm the effectiveness of the new rule.

Preserve each accepted graph that passes this test. For a failed
support continue with the next attempt in the same slot using the
original attempt limit. Keep the assigned target family, class count,
requested width and fraction of categorical features fixed. Individual
category ceilings can change across attempts as in the original draw.
Preserve the previous selection and files separately. Record the
earlier rejection history, every new attempt and the new selection.
A missing slot prevents publication.

No query label or query match enters the diversity rule. Keep the
[separate development graphs](graph-holdout.md), common validation
panels, real development inputs and four-source control unchanged.
Report matches again on all selected tables before training. A lower
match rate alone cannot demonstrate better transfer.
