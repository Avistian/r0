# Standalone mixed-feature populations

`MixedFeaturePlan` and `sample_mixed_features` implement a feature-only input
population for direct generators. Unlike a fitted-tree population, this API has
no target-generation settings, dummy labels, fitting table or estimator. It
returns `MixedFeaturePopulation`, including inputs, feature cardinalities, raw
draws and initial/final RNG snapshots. `mixed_feature_population_from_dict` reopens
that record and checks the retained draw custody.

The feature laws follow the disclosed structure in
[Mitra v1 Appendix A.2.1](https://arxiv.org/html/2510.21204v1#A1.SS2): a sampled
categorical fraction determines `floor(fraction * (features + 1))` selected columns;
indices are sampled uniformly without replacement; numeric columns are Gaussian;
category counts are positive geometric draws and categorical values use their
multinomial probabilities. Gaussian parameters, geometric probability and category
masses remain explicit r0 settings where the paper leaves them unspecified.
The symmetric Dirichlet mass law is a named extension, not a recovered source law.

The finite matrix is generated once. Each categorical column records its actual
cardinality, including a valid one-category column. No fake extra category or
label is introduced. A fraction yielding more categorical columns than the width,
a geometric draw above its cap, nonfinite arithmetic, or a declared resource
limit rejects the operation. It does not clip, retry or silently change the law.
The caller's RNG advances only after successful record validation.

Bounds are 1–20000 rows and 1–256 features, further restricted by caller-owned
`CausalLimits`. Admission occurs before row-sized allocations. Retained JSON
metadata is also bounded before decoding. Those estimates do not represent a
measured process-memory cap.

```python
import numpy as np

from r0.modules import priors as p

population = p.sample_mixed_features(
    p.MixedFeaturePlan(categorical_fraction=(0.2, 0.8)),
    rows=64,
    features=5,
    rng=np.random.default_rng(28),
)
```

Twelve focused checks cover an independent discrete-CDF/multinomial oracle for
five NumPy engines and both probability laws, Gaussian values, final stream
advancement, JSON replay, tamper rejection, no-category and single-category
populations, resource admission and rollback after a rejected geometric draw.
Evidence is ignored under `docs/evidence/issue-28-mixed-features/`.

The directly sampled forest core and graph adapters already exist. Composing
this feature population with the frozen/per-row forest lifecycles into a standalone
`generate_task` recipe, archive/CLI request and campaign profile remains required.
This component alone does not close the direct-forest delivery requirement.
