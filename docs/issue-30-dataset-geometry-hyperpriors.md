# Explicit normal, uniform and beta dataset geometry

`sample_dataset_geometry(template, plan, seed=..., task_id=...)` draws global dataset
geometry from caller-authored law catalogs. `dataset_geometry_request` binds a
successful retained proposal to one existing generation request, preserving its
sampled mechanism family. Refused proposals retain every numerical draw and reason;
there is no clipping, reroll or automatic replacement.

This scopes L2.structure.01–.03 to their actual primary-source meaning.
[LimiX-2 v1 §4.1](https://arxiv.org/html/2609.17488v1#S4.SS1) discusses distributions
for global dataset hyperparameters, not arbitrary frozen-function parameter fields.
The paper names normal/uniform/beta alternatives but does not publish their ranges,
weights or discrete conversion rules. This API makes those choices explicit.

## Required controls

`GeometryScalarLaw(family, parameters, conversion)` supports:

| Family | Parameters | Raw draw |
| --- | --- | --- |
| `normal` | `(mean, standard_deviation)` | Untruncated Gaussian |
| `uniform` | `(lower, upper)` | Uniform on the declared interval |
| `beta` | `(alpha, beta, lower, upper)` | Affine-scaled beta draw |

`conversion` is `identity`, `floor` or `nearest-even`. Count roles require one of the
integer conversions; the context fraction requires identity. `GeometryParameter`
contains up to16 alternative laws with required positive integer weights. Separate
keyed streams choose the law and draw its value for each named role, so changing
one role's catalog does not perturb the others.

`DatasetGeometryPlan` requires rows, features and context-fraction parameters,
minimum context/query counts and `signal_policy="all-features-active"`. The returned
linear task envelope keeps task type, class count, noise, separation and split seed
from the template. Every sampled feature is a signal/active feature in this named
profile. Context rows are `floor(rows * fraction)`; the existing split seed chooses
which rows occupy those positions.

Rows must fall in16..4096, features in1..64, and the fraction strictly between0 and1.
Minima must also hold. These are explicit finite admission caps. A negative normal
row draw remains a refused negative draw; it never becomes the minimum row count.
All three roles are drawn before semantic admission so a refusal still has complete
proposal custody. Parameter validation rejects nonfinite/unbounded controls before
sampling. A pure geometry draw performs no task generation or learner execution.

## Generate a proposed task

```python
from r0.modules import generation as g
from r0.modules import priors as p

rows = g.GeometryParameter((g.GeometryScalarLaw("normal", (96.0, 8.0), "nearest-even"),), (1,))
features = g.GeometryParameter((g.GeometryScalarLaw("uniform", (2.0, 9.0), "floor"),), (1,))
fraction = g.GeometryParameter(
    (g.GeometryScalarLaw("beta", (2.0, 3.0, 0.5, 0.9), "identity"),), (1,)
)
plan = g.DatasetGeometryPlan(rows, features, fraction, 16, 8, "all-features-active")
task_template = p.LinearRecipe(noise_ratio=0.5)
proposal = g.sample_dataset_geometry(task_template, plan, seed=71, task_id=4)
run_template = g.RunRequest(
    task_template,
    seed=0,
    count=1,
    max_seconds=30,
    max_bytes=8 * 1024**2,
    sampling=g.RecipeSampling("polynomial"),
)
# Persist asdict(proposal) whether ready or refused; never silently reroll.
if proposal.status == "ready":
    request = g.dataset_geometry_request(run_template, proposal)
```

The adapter requires the matching linear task envelope and no graph-construction
adapter. It returns `count=1`, the proposal seed and its global task ID; ordinary
save/reload and online iteration then apply. It verifies the proposal by exact
recomputation before creating the request. Store the complete proposal as a
**companion manifest**: the dataset archive retains the realized task recipe,
while the companion retains how the global geometry was sampled.

Task-type sampling, separate categorical-feature counts and arbitrary graph-width
rewrites are separate interfaces and are not implemented by this adapter. In
particular, no normal-to-task-type conversion is invented. Supply explicit task
families in a portfolio and retain its weights. `verify_dataset_geometry` checks a
JSON receipt against the original template/plan/identity.

## Retained independent witness

[Summary](examples/dataset-geometry/summary.json) and
[raw scalar draws](examples/dataset-geometry/draws.csv) retain64 predetermined draws
for each of the three row-law families. Their empirical means are compared with
independently calculated analytic means and standard errors; this finite check is
not a distributional/source-equivalence proof. The witness retains an additional
negative-row refusal and runs all three task types under all three law families:
**nine saved/online lifecycle matches**, zero training steps.

```sh
python scripts/run_check.py python scripts/verify_dataset_geometry.py \
  --out /tmp/dataset-geometry-witness-new
```

The complete local packet `/tmp/issue29-dataset-geometry-witness` includes the frozen
manifest, all192 scalar records, retained refusal, nine geometry receipts/archives
and production/driver hashes. Nine focused tests cover literal conversions, raw
refusal custody, law choice, independent role streams, receipt tampering and public
save/online behavior. This is a finite numeric geometry component, not a complete
LimiX-2 generator or measured training benefit.
