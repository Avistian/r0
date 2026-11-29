# Sampled XGBoost parameters for actual populations

The depth/count sampler now accepts an explicitly versioned actual-population
plan. It retains the true fitting row count, including support sets below 32
rows, rather than substituting independent Gaussian inputs or padding the table.
The existing independent profile retains its 32–1024-row envelope.

```python
import numpy as np
from r0.modules import priors as p

prior = p.XGBoostParameterPrior(
    p.PopulationXGBoostPlan(rows=8, input_width=2, output_width=2),
    version="population-xgboost-parameter-prior-v1",
)
sample = p.sample_xgboost_plan(prior, rng=np.random.default_rng(28))
assert isinstance(sample.plan, p.PopulationXGBoostPlan)
fit = p.fit_population_xgboost(
    sample.plan,
    inputs=np.arange(16, dtype=np.float64).reshape(8, 2),
    population="support-only",
    target_rng=np.random.default_rng(29),
    backend_rng=np.random.default_rng(30),
)
```

The pinned law still draws two exponential values with scale 2, applying
`min(4, 2 + floor(draw))` to depth and `min(4, 1 + floor(draw))` to estimator
count. The separately named r0 extension admits configurable rates/caps. Both
retain uncapped raw values, initial/final RNG snapshots, the prior and the exact
realized plan. Population samples use `sampled-population-xgboost-plan-v1`;
`sampled_xgboost_plan_from_dict` restores and verifies them without fitting.
Prior, sample and plan versions must agree on the fitting lifecycle. Existing
independent records retain their serialization and are not implicitly upgraded.

Population fitting still uses the actual supplied rows, with no extra input
stream. Its existing conservative workspace estimate may reserve the equivalent
of at least 32 rows; that is a resource bound, not a change to the data. Caller
limits are checked before sampling or restoring RNG state. The independent-graph
sampler rejects population priors rather than silently changing their semantics.

Focused evidence checks the law against NumPy across three engines and row
counts 1, 8, 16, 31, 32 and 1024, exact JSON replay, tampering, resource rejection,
and a real eight-row fit against a separately trained native XGBoost model.
Logs are retained under ignored `docs/evidence/issue-28-population-xgboost-parameters/`.
The [sampled actual-parent graph API](issue-28-sampled-population-xgboost.md) now
binds these parameter receipts to fitted graphs and saved tasks. The [automatic TabICL architecture composition](issue-28-tabicl-population-tree.md)
is now available. These components do
not close the whole source profile or #28–30.
