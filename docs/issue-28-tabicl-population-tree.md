# TabICL architecture with actual-population fitting

`sample_tabicl_population_tree_graph` now composes the noncausal architecture,
sampled depth/count plans and fitting on actual incoming parent values. Its
default is `batch-refit-reference`: every tree stage fits on the retained task's
whole incoming batch. The existing `sample_tabicl_tree_graph` remains the separate
independent-Gaussian-fit adaptation.

The [pinned source](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_tree_scm.py#L193-L269)
uses one or two hidden stages, shared width 3–9, an extra output stage and no noise
at the first tree stage. Later stages use fixed or presampled Gaussian scales.
Each stage samples its own capped exponential depth and estimator count. The
new helper combines these existing rules with actual-parent fitting; later fits
see the previously fitted stages and their structural noise.

```python
from pathlib import Path

import numpy as np
from r0.modules import generation as g, priors as p

task = p.LinearRecipe(rows=64, context_rows=48, features=2, signal_features=2, active_features=2)
graph = p.sample_tabicl_population_tree_graph(
    task,
    seed=28,
    task_id=0,
    architecture_rng=np.random.default_rng(1),
    parameter_rng=np.random.default_rng(2),
    target_rng=np.random.default_rng(3),
    backend_rng=np.random.default_rng(4),
)
request = g.RunRequest(
    graph,
    seed=28,
    count=1,
    max_seconds=60,
    max_bytes=16 * 1024**2,
)
result = g.run_generation(request, Path("tabicl-population-run"))
assert result.completed == 1
assert g.run_generation(request, Path("tabicl-population-run")).attempted == 0
```

Batch/support recipes bind one original fitting identity. Generate another source
dataset by constructing a new graph with a new task ID and fresh injected streams;
increasing a frozen request's count is not new-source generation. Serialized
`RunRequest` JSON also works through `r0 generate`, including reopening/resume.
This helper has not yet been added as a new default campaign cell or notebook pin.

## Explicit lifecycle choices

| `population` | Fitting rows | Emission identity |
| --- | --- | --- |
| `batch-refit-reference` (default) | All task rows, at most 1024 | The exact supplied `seed` and `task_id` |
| `support-only` | Original context rows, 1–1024 | The exact supplied `seed` and `task_id` |
| `independent-ancestors` | `fit_rows`, default 128, range 16–1024 | A different identity from the fitting population |

For batch/support modes, optional `fit_rows` must equal the actual population
size. It never truncates or pads fitting inputs. Independent ancestors retain
real root and fitted-parent distributions, distinct from fitting every layer on
unrelated Gaussian inputs. These additional lifecycle choices are explicit r0
options; they are not all attributed to the source's batch-forward behavior.

The `root` control accepts joint, coordinate-law, sampled-coordinate-law and
frozen-prototype roots. Root width must equal the task feature count. Changing
roots changes actual fitting inputs, while leaving the architecture and parameter
stream laws unchanged. Regression and binary tasks use one output channel;
multiclass tasks use the requested class count. Existing r0 target-link semantics
apply to these scores.

## Retention, verification and limits

The returned `SampledXGBoostPopulationGraph` retains realized architecture,
per-channel noise scales, parameter priors and raw draws, native fit records,
actual parent populations, row identities and fit-prefix bindings. Architecture
is retained as realized geometry, without an additional architecture-sampler RNG
receipt. Reopening and tracing use frozen models; a new input batch requires a
new construction. All four injected streams roll back if any later stage fails.

The helper uses bounded explicit CPU backend settings, separate RNG streams,
float64 graph arithmetic and finite-input rejection. It does not claim bitwise
upstream execution, the complete root/hyperparameter mixture, historical backend
defaults, or source NaN replacement. Whole-profile and campaign qualification
remain separate from this composition.

Focused checks cover both hidden-depth outcomes, fixed/presampled noise,
regression/binary/multiclass output geometry, actual batch inputs, support and
independent populations, custom roots, single-row support, archive replay,
repeated-row tracing and late-fit all-stream rollback. The independent helper's
complete graph records and five final RNG snapshots match their pre-extraction
identities for retained regression/multiclass examples. Evidence remains ignored
under `docs/evidence/issue-28-tabicl-population-tree/` and the preceding sampled
population packet. Latest full-suite acceptance remains pending.

For many fresh source tasks, the [task-addressed construction path](issue-28-tabicl-construction.md)
now supplies automatic per-task architecture/parameter/fit streams, ordinary CLI
save/resume and fresh coverage admission. The frozen helper example above keeps
its original single-fitting-identity contract.
