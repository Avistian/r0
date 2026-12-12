# Do feature pairs improve held-out prediction?

A curved response to a single feature can defeat a linear baseline.
Compare an additive model that can fit such curves with the same model
plus products of distinct features. Both use the same context and query
rows. This offline probe runs after the policy and delivery list are fixed.

- Keep discrete levels for columns with at most ten finite context values.
  Use context quantile bins otherwise. Treat missing values as a level.
  Unseen query levels receive a zero contrast.
- For each nonconstant column, use a simplex code with unit norm and equal
  inner products between different levels. The additive kernel is the mean
  of the per-column Gram matrices. The pair kernel averages elementwise
  products of the Gram matrices for distinct columns. This is equivalent
  to a ridge model on all cross-column tensor products of the codes.
- Center using context rows and use unit ridge penalty in both fits.
  Compare squared error on 410 query rows relative to the constant
  context-mean predictor. Classification uses one-hot targets and raw
  vector predictions. Regression uses the continuous response.
- Report pairwise minus additive score per table. Record the median,
  upper tenth boundary and fractions above +0.02 and below −0.02.
  These cutoffs are descriptive. A zero denominator is unscored.
- Sample 128 classifications and 64 regressions per delivery and per
  accepted reference, using the same address priorities across policies.
  Retain family and task breakdowns. Reused tasks share a score and do
  not constitute independent evidence across policies.

The nonlinear additive fixture had zero gain. XOR had a gain of 0.99948.
The explicit two-column tensor and query-isolation checks also passed.
A gain indicates that these pair features aid this predictor. Correlated
inputs, discretization, noise, scale and regularization can affect the
estimate. No causal inference or claim about higher-order interactions
follows. Open benchmark labels are outside this diagnostic.

After each completed synthetic audit in [the replay](run.md), run

```bash
python "$S/joint_interactions.py" "$O" "$W" "$j"
```

For a new snapshot, aggregate all complete blocks into a fresh directory.

```bash
python "$S/interaction_report.py" "$O" "$O/pair-report"
```
