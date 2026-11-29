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

This example creates two tasks with ExtraTrees fitted on independent synthetic
ancestor rows, bootstrap enabled, and a half-table sample per tree. Repeat the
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

This plan supplies explicit fixed controls. Sampling laws for these new fields,
shared populations across separately configured fitted nodes, and extending the
controls to support-only/batch-refit population plans remain separate generator
work. Existing parameter hyperpriors do not silently accept or ignore these new
fields. A finite mixture of authored plans can be expressed through campaign
strata. No original paper's undisclosed distribution is inferred from this r0
extension, and no remaining backend option is transferred to UI issue #126.
