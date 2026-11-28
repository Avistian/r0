# Mitra fit-and-predict populations

`generate_mitra_population` composes the existing mixed-population fit with fresh
features and native predictions. It covers DT, ExtraTrees, RF and GBDT classifier
and regressor backends. The returned `MitraPredictionPopulation` retains the fit,
fresh input table, hard predictions, initial/final prediction RNG state, and raw
feature draws. `predict_mitra_population` draws another population from an existing
fit without refitting. `mitra_population_from_dict` reopens the JSON record without
importing or fitting sklearn.

[Mitra v1 Appendix A.2 and Algorithm 2](https://arxiv.org/html/2510.21204v1#A1.SS2)
describe fitting on a separate synthetic table, sampling new features and returning
backend predictions. Classification uses classifiers and direct categorical
labels, without quantile buckets. The paper leaves several settings unspecified.
This API records them as explicit r0 choices, not an exact reproduction claim.

## Population contract

The named `shared-fit-feature-laws-r0-v1` policy preserves the fit's numeric versus
categorical column identities, cardinalities, and category probabilities. It draws
new Gaussian values and new category codes. For the Dirichlet extension it reuses
the retained probability vector, rather than substituting a uniform distribution
or drawing new masses. Numeric mean and scale come from `MixedFitPopulation`.

Sharing those population parameters between fitting and prediction is an explicit
interpretation. The paper does not spell out their lifecycle for both tables.
Independent resampling of the feature layout is not implemented by this policy.
No fitting row is substituted for a fresh row, no class is injected, and there is
no retry, quantile conversion or probability sampling of output labels.

All four injected streams must be distinct. Generation commits their states only
when the entire fit/predict operation succeeds. Backend rejection, nonfinite values
and resource failures leave caller RNGs unchanged. Reopening checks deterministic
feature draws, output predictions and retained RNG custody. This validates the
record against its frozen backend; it does not certify that arbitrary supplied
split tables were originally trained by sklearn.

The current bounds are 1–1024 fitting rows and 1–20000 prediction rows, with caller
`CausalLimits` applied before fitting/allocation and to the retained record. These
are bounded implementation limits, not paper limits or measured process RSS.

## Usage

```python
import json
from dataclasses import asdict

import numpy as np

from r0.modules import priors as p

population = p.generate_mitra_population(
    p.PopulationTreePlan(family="rf", task="classification", input_width=5, rows=64, classes=3),
    mixed=p.MixedFitPopulation(categorical_fraction=(0.4, 0.4)),
    rows=128,
    input_rng=np.random.default_rng(100),
    target_rng=np.random.default_rng(200),
    backend_rng=np.random.default_rng(300),
    prediction_rng=np.random.default_rng(400),
)
record = json.loads(json.dumps(asdict(population)))
restored = p.mitra_population_from_dict(record)
assert restored == population
```

The caller should persist the generating revision alongside this record. Backend
version and settings are retained in `population.fit`.

## Verification and remaining integration

Twelve focused checks include all eight family/task combinations against separately
reconstructed sklearn models on fresh rows, exact category-law reuse, no-refit
reopening, tamper rejection, four-stream rollback after backend and prediction failures, and
resource rejection before fitting. Raw failures from development remain in the
ignored `docs/evidence/issue-28-mitra-population/` packet.

This population API is not yet a shared `generate_task` recipe, CLI request,
resumable task archive or campaign cell. Those integrations, source-option audit,
and full-repository verification remain required. It does not include the separate
directly sampled forest variants, which already have their own component APIs.
