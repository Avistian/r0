# Sampled Kumo-style high-cardinality codes

`KumoHighCardinalityPlan` and its ordered observation stage bind K1.boundary.05:
stage 2/3, a 0.05 table gate, at least 201 rows, and one to three chosen numerical
columns. The [primary A.4 description](https://arxiv.org/html/2611.23001v1#A1.SS4)
specifies rank recoding with more than 200 categories and power-law sizes.
The category count/exponent distribution, exact integer allocation, tie handling
and calibration population are not specified there; every such choice is explicit.

The caller supplies finite column-count choices (1–3), category-count choices
(201–4096), a positive power exponent, context/population fit scope, and the named
allocation/tie policies. Choice tuples are sampled uniformly. Only continuous/count
features are eligible; existing categorical variables are preserved. Selected
column-count/category-count infeasibility is retained without clipping or retry.

The authored finite allocation gives every category one row, then apportions the
remaining rows in proportion to rank raised to minus the exponent. Floors plus
largest remainders preserve the exact total; lower ranks break remainder ties.
This positive integer adaptation is not claimed to reconstruct undisclosed source
allocation details. Even at 201 rows all 201 categories are actually occupied.
The receipt records fit counts and observed counts, not merely vocabulary size.

Features are ordered by `(value, original row index)` so tied values have an
explicit stable tie rule. Retained inclusive boundaries map all rows into codes.
Context scope fits only context features and requires enough context rows for
the requested categories. Population scope is explicitly transductive: all
feature rows affect ranks; no target labels are read. Query-only categories may
be absent under context calibration, and no dataset is rerolled to repair this.
All-tied inputs can still receive multiple rank codes under this authored tie rule;
these row-order codes are not evidence of meaningful input diversity.

```python
plan = p.KumoHighCardinalityPlan(
    stage=2,
    column_counts=(1, 2, 3),
    category_counts=(201, 257),
    exponent=1.0,
    fit_scope="population",
    ties="value-then-original-row-index",
    allocation="one-per-category-plus-largest-remainder-power-law",
)
sequence = p.ObservationSequence((p.KumoHighCardinalityObservationStage(plan),))
request = g.OrderedObservationRequest.from_sequence(sequence, seed=30)
```

The stage replaces selected schemas with categorical vocabularies and clears
observed posterior probabilities when applied. Source targets/probabilities remain
in observation truth. The existing sequence decoder, source restoration, archives
and online production use the same path. Geometry/metadata/work limits are checked
before arrays; rank lookup uses bounded binary search rather than a rows-by-categories
matrix. Stage-off, row-ineligible, gate-off and refused-column outcomes are retained.

Focused checks cover scalar counts, more than 200 observed categories, ties,
context isolation, infeasible proposals, stage/row/probability gates, invalid plans,
strict decoding, archives, online parity and posterior custody. The independent
[12-column scalar witness](examples/kumo-high-cardinality/summary.json) checks four
finite shapes/exponents. Full `make check` is required; T7/T12 smoke/eval commands
remain unavailable and therefore NOT_RUN. No complete source prior or training
benefit claim follows from these component checks.

The table percentage is the gate probability, not a guaranteed realized application
rate: stage, row, column eligibility and explicit admission outcomes remain visible.
