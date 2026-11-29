# Explicit forest resampling

`priors.ForestSamplingPlan` extends the independent synthetic fitting path with
RF/ExtraTrees bootstrap and feature-subsampling controls. It has its own
`explicit-forest-resampling-r0-v1` version. Existing `FittedTreePlan` requests keep
their original fields, defaults and identities: RF bootstraps by default,
ExtraTrees does not, and their original feature settings remain unchanged.

Both existing backends already fit their component trees against one shared
synthetic input/target table. The new controls expose variations of that contract;
they do not introduce a new fitting population for each tree.

| Control | Explicit support |
| --- | --- |
| `bootstrap` | Boolean. Sampling with replacement when true; all fitting rows when false. |
| `max_samples` | `None` for the full fitting-row count, an integer from 1 through the fitting-row count, or a floating fraction in (0, 1]. Non-None values require bootstrap. |
| `max_features` | `None`, `sqrt`, `log2`, an integer from 1 through input width, or a floating fraction in (0, 1]. |

The same RF/ExtraTrees classifier and regressor backends are used. Library version,
complete estimator parameters, synthetic input/target tables, seeds, raw draws and
exported split/leaf tables remain in the fit receipt. Fraction-to-count conversion
and internal bootstrap RNG consumption belong to that recorded backend version.
The caller's input, target and backend-seed streams remain separate.

For example, a 64-row fit with `bootstrap=True, max_samples=0.5` draws 32 row
positions with replacement for each tree in the checked backend. Repeated indices
are valid. Feature selection is performed at splits; it is not a one-time deletion
of columns from the shared table. A tree may inspect more features while searching
for a valid split, so the feature budget is not an assertion about the total number
of distinct columns used anywhere in a realized tree.

## Generate, retain and resume

```bash
uv run r0 generate --config configs/generation/forest-resampling-cpu.json --out /tmp/r0-forest-resampling
```

This fixed-construction example creates two episodes of one ExtraTrees mechanism
fitted on independent synthetic ancestor rows, with bootstrap enabled and a
half-table sample per tree. Use the per-task example below for fresh mechanisms. Repeat the
command to resume the same output. The fit table is independent of the episode's
context/query rows. Loading the archive restores the exported frozen model and
validates request/fit metadata without fitting again.

Use `fit_fitted_tree` directly for a frozen fit or use the existing `fitted` graph
construction with the new plan. `fitted_plan_from_dict` decodes either old or new
plans. Existing node, tree, class and memory bounds apply conservatively using the
full fitting-row count, even when a smaller bootstrap sample is selected.

## Checks and remaining breadth

Independent backend comparisons exercise RF and ExtraTrees, regression and two/
five-class classification, bootstrap on/off, fractional and integer sample sizes,
class probabilities, full-table row identities when bootstrap is disabled, and
receipt reopening. The public guarded run also checks saved archives and resume.
Retained numerical examples include actual bootstrap indices and predictions;
they do not establish downstream training benefit or production throughput.

`ForestSamplingPlan` supplies fixed controls; the versioned prior below samples
them per task. Shared populations across separately configured fitted nodes remain separate
generator work. Actual support/batch/mixed population controls are described below. No original paper's undisclosed distribution is inferred
from this r0 extension, and no backend option is transferred to UI issue #126.

## Per-task parameter laws

`priors.ForestSamplingParameterPrior` uses version
`forest-sampling-parameter-prior-r0-v1` and a `ForestSamplingPlan` base. It composes
with existing family/depth/tree-count/fit-row/class/tie controls that are actually
used by RF/ExtraTrees. It uses the existing `sample_fitted_tree_plan` API,
`sampled-fitted` graph construction, archive decoding and guarded CLI.

| Field | Law values |
| --- | --- |
| `bootstrap` | Fixed or categorical names `on` and `off`, mapped to actual booleans. Categorical probabilities may be supplied explicitly. |
| `max_samples` | Integer counts, floating fractions, or `all` mapped to None. |
| `max_features` | Integer counts, floating fractions, `sqrt`, `log2`, or `all` mapped to None. |

For both size controls, laws include fixed values, categorical mixtures, inclusive
or exclusive integer-uniform counts, capped-exponential counts, uniform fractions
and log-uniform fractions. Continuous supports must lie in (0, 1], integer count
supports must fit the smallest admitted row count or input width, and symbolic
values require fixed/categorical laws. A degenerate continuous interval [1, 1]
means fraction 1.0, not integer count 1. Integer 1 in a fixed/categorical law still
means one row or feature.

Every declared combination must be valid before any draw. Bootstrap-off support
cannot coexist with non-`all` max_samples support, even if the incompatible choice
has zero declared mass. Use separate valid regimes in a campaign mixture for
conditional policies. There is no rejection loop or silent normalization of
invalid combinations. Admission uses the full-table fit envelope, so smaller
bootstrap samples do not silently expand the memory budget.

The parameter stream is separate from fitting inputs, targets and backend seeds.
Raw scalar draws, their order, requested laws and realized plan stay in the
sampled fit receipt; reopening verifies the plan against those draws. Legacy
parameter priors retain their old version, support and draw order. The new law
names are explicit r0 choices, not a pinned paper hyperprior.

```bash
uv run r0 generate --config configs/generation/sampled-forest-resampling-cpu.json --out /tmp/r0-sampled-forest-resampling
```

This four-task example wraps `sampled-fitted` with `per_task_construction`, so
each global task ID selects a fresh parameter/input/target/backend construction
stream. It varies RF/ExtraTrees family, estimator count, sample fraction and
feature choice. Without this wrapper, ordinary graph construction keeps one
frozen fit across the run. Coverage admission rejects a per-task fitted source
whose selected fit cannot reach any observed/target readout; this necessary
structural check is not proof of functional diversity. Repeat it to resume. Four draws are a workflow
example, not evidence of complete distribution coverage or training benefit.


## Actual fitting populations

`priors.PopulationForestSamplingPlan` exposes the same fixed bootstrap and feature
controls with version `population-forest-resampling-r0-v1`. It accepts 1..1024
actual fitting rows, including one-row support. Integer sample counts are checked
against those actual rows, never against a padded independent-fit population.
The original `PopulationTreePlan` defaults and serialized identity are unchanged.

Use `fit_population_tree` or `fit_population_graph` with `support-only`,
`batch-refit-reference`, or `mixed-independent`. The standalone `MitraRecipe`
also accepts this plan. `population_plan_from_dict` decodes both plan versions;
fit receipts retain and verify the three controls against backend parameters.
These are explicit r0 controls, not an assertion that every source paper used them.

```bash
uv run r0 generate --config configs/generation/population-forest-resampling-cpu.json --out /tmp/r0-population-forest
```

This example fits each task on its actual 16 support rows. The query rows are not
used for fitting; repeating the command resumes saved tasks. Batch-reference mode
instead fits all declared episode rows and must remain explicitly identified as
that reference lifecycle. Mixed-independent mode fits an independent synthetic
table. Each mode retains the selected full table even when individual component
trees bootstrap fewer rows. Backend-version rules determine fractional rounding,
including their one-row minimum and small-bootstrap warnings.

The focused oracle matrix covers both backends, regression and five declared
classes (including missing classes), all three population modes, one-row support,
integer subsampling and bootstrap disabled. Public archive/resume cases cover all
three modes; the standalone mixed recipe also round-trips. Shared tables across distinct fitted graph nodes remain separate work. Population
hyperpriors use the explicit type below; the independent
`ForestSamplingParameterPrior` is not accepted as a population hyperprior.


## Sampled controls for actual populations

`priors.PopulationForestSamplingParameterPrior` has version
`population-forest-parameter-prior-r0-v1`, a `PopulationForestSamplingPlan` base,
and an explicit population mode. It uses `sample_population_tree_plan` and
`sample_parameterized_population_graph`. The existing `sampled-population-fitted`
construction exposes it through request JSON, CLI generation and retained archives.
It offers the same seven size laws and categorical bootstrap choices documented
above, combined with the applicable family, depth, estimator, class and tie laws.

Support-only and batch-reference modes bind the base row count to the selected
episode and reject a `rows` law. Mixed-independent mode permits row-count laws
down to one. Every integer bootstrap option must fit the smallest admitted table;
invalid combinations are rejected before sampling, including zero-probability
categorical entries. To mix bootstrap-off and fractional bootstrap regimes, use
separate source regimes: independent marginals do not silently become conditional
laws. Resource admission still budgets the full fitting table and all retained
raw draws. Parameter and fitting streams roll back together on a later failure.

```bash
uv run r0 generate --config configs/generation/sampled-population-forest-cpu.json --out /tmp/r0-sampled-population-forest
```

This four-task support-only example samples RF/ExtraTrees, estimator counts,
bootstrap fractions and feature choices. Population construction already binds
parameters and actual fit rows to each task identity; no frozen-fit wrapper is
needed. Repeating the command resumes the same archive. Reopening verifies raw
parameter replay, effective row binding, fit-plan equality and backend settings.
Appending query rows leaves the original support fit and parameter samples
unchanged. The sample demonstrates the workflow; four tasks do not establish
population-wide functional diversity or 100M throughput.

Parameter custody and sampled-plan/fit binding compare numeric types exactly.
Changing an archived integer `1` (one sample or feature) to floating `1.0`
(the full fraction) is rejected even though ordinary Python equality treats
those values as equal. This applies to independent and population sampling.
