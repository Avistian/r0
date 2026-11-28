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

## Shared task, CLI and resume integration

`MitraRecipe` supplies the population plan, mixed-feature settings, output rows,
context rows and split. `generate_task(recipe, seed=..., task_id=...)` derives four
role-specific streams from that source identity and returns a native task. Each
new task ID fits a new mechanism. Changing only the split or context size preserves
the source dataset identity. Classifier outputs remain original category codes;
unused classes are not filled in or relabeled. Regression retains backend values.
The schema marks categorical features and records their full vocabularies.

```sh
r0 generate --config configs/generation/mitra-cpu.json --out /path/to/mitra-run
```

Repeat that command with the same output directory to resume. The checked example
committed four tasks, then produced zero new tasks on resume. Set `plan.family` to
`dt`, `extra_trees`, `rf` or `gbdt`, and `plan.task` to `classification` or
`regression`. The existing plan exposes depth, estimator count, classifier class
count and backend options. No family is silently substituted.

Saved `RealizedMitraRecipe` records bind the fitting and prediction populations to
the source identity. Replay and archive loading validate their records without
refitting; a frozen record rejects a different seed/task ID. Use its `.request`
for fresh tasks. Native tasks reject generic target-adapter pair operations.
CPU and caller limits are enforced by the run preflight.

The fresh-task coverage gate accepts `MitraRecipe` and rejects frozen realizations.
This permits explicit coverage strata. The opt-in V3 campaign adds 32 Mitra
cells; V4 retains those cells and adds direct forests. The current Colab notebook
pins the V4 generator; earlier campaign versions remain unchanged.

A local eight-variant check committed two tasks per family/task combination,
reopened all 16 saved tasks and attempted zero tasks on every resumed run. The
shared task checks also compare classifier predictions with an independent
backend, verify no-refit archive replay, source/split identities, tamper rejection
and resource preflight. Evidence is ignored under
`docs/evidence/issue-28-mitra-task/`. Full-repository verification remains pending.
These checks are not a 100M throughput or downstream-quality qualification.

Directly sampled forests also have a separate [standalone task API](issue-28-direct-forest-tasks.md).
The [Mitra option audit](issue-28-mitra-option-audit.md) maps all 23 required
M1 records and identifies the remaining mixture qualifications.
