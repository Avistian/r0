# V13: shared fitting and ordered observation coverage

`generator-campaign-candidate-v13` retains all 1,636 V12 source requests,
weights and floors and appends 48 explicit joint-composition cells (1,684 total).
V12 and earlier definitions remain unchanged. V13 has a new campaign tag,
plan identity and allocation: use a fresh output directory/checkpoint.

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v13",
    total=100_000_000,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

Exact allocation and canonical serialization use the existing lazy planner;
planning does not draw 100M pools or fit their estimators. The complete plan
must fit the existing 8 MiB document bound. Floors and mixture weights remain
explicit r0 portfolio choices, not paper mixture probabilities.

## Added combinations

Every cell fits two compatible sibling mechanisms on one independently sampled
32-row numeric synthetic X/y population. A DT sibling is paired with RF,
ExtraTrees, gradient boosting or actual CPU XGBoost, using regression or binary
classification fitting contracts. Fits have depth two; the ensemble sibling
has two estimators. Prediction episodes have 32 rows, 16 support rows and one
observed feature. Regression exposes the first fitted sibling as that feature;
binary cells expose the numeric Gaussian root and average the two fitted sibling
outputs in a downstream numeric target node. Thus both fitted mechanisms affect
emitted data; the binary average is an explicit r0 composition, not a paper recipe.
Regression uses the second sibling directly for its target score.
Binary episode targets use the existing functional task adapter; these cells
do not claim reproduction of native classifier labels or paper training priors.

Three outer row policies remain distinct: full population, a shared bootstrap
index vector, and independently drawn sibling bootstrap index vectors. Backend
internal bootstrap is a separate estimator setting: RF still bootstraps internally
even when the outer policy supplies the full table. Saved fits retain the pool
identity, selected X/y rows, outer indices and backend parameters. The independent
pool is not the episode support table and never uses episode query labels.

Each source/row-policy cell has two ordered observation pipelines:

- Mild: Gaussian measurement noise (scale 0.05), then support-fitted moments.
- Strong: MCAR masking (probability 0.25), immediate support-mean imputation,
  Gaussian measurement noise (scale 0.3), then support-fitted moments.

Only numeric observed features are transformed. Labels are not observation-fit
inputs. Imputation and moments retain their existing support-only fitting boundary;
the sequence order is saved and verified on replay. These are fixed explicit
severity cells, not an undisclosed severity sampler. Each request has a 60-second
budget and 32 MiB archive bound; resource limits do not qualify concurrency.

## Qualification boundaries

This supplies a finite O30-06 shared-fit/ordered-observation coverage slice, not
all compatible Cartesian products. Multiclass shared-backend compositions,
native categorical features, categorical encodings, nonlinear quantiles, target
noise/transforms, query shifts, latent-driver masks, sampled row-policy laws,
more than one shared group and larger resource regimes are not added here.
Existing APIs and older campaign cells retain their own supported options.

Unlucky classification populations or bootstrap draws can lack a required class;
existing backend admission rejects such candidates rather than injecting labels
or redrawing another family. Successful small fixtures, exact 100M planning and
canonical replay do not establish 100M acceptance, diversity, downstream quality,
throughput or storage feasibility. Raw verification evidence remains gitignored.
