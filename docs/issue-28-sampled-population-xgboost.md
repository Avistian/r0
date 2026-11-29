# Sampled XGBoost graphs fitted on actual parents

`sample_parameterized_xgboost_population_graph` combines retained depth/count
sampling with sequential fitting on actual synthetic parent values. It accepts
functional, native, native-vector and converted authored graphs. The resulting
`SampledXGBoostPopulationGraph` is a generator recipe: task generation, request
JSON, archives, resume, saved-task validation and headless row tracing retain
its parameter samples alongside the fitted models.

Each node's record binds the prior, raw exponential draws and initial/final RNG
snapshots to exactly the plan used by that node's fit. Successive nodes must
continue the same parameter stream. The existing fit records additionally retain
actual input/target arrays, original row IDs, backend controls, fit-stream chains
and ancestor-prefix identities. Later nodes fit on values from the already fitted
ancestors. They do not use the original placeholder functions or fresh Gaussian
substitutes for those parents.

The three existing fitting lifecycles remain distinct:

- `support-only`: only the task's context rows participate in fitting.
- `batch-refit-reference`: all rows of the retained task participate in fitting.
- `independent-ancestors`: a separately identified ancestor population is used;
  its fitting identity must differ from the emitted query identity.

Here is a complete two-stage regression example:

```python
from pathlib import Path

import numpy as np
from r0.modules import generation as g, priors as p

task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
base = p.FunctionalCausalRecipe(
    task,
    (
        p.FunctionalCausalNode(
            (),
            p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))),
            p.JointRootBase("gaussian", 2),
        ),
        p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((0.0, 0.0),))),
        p.FunctionalCausalNode((1,), p.FrozenLinearFunction(((0.0,),))),
    ),
    ((0, 0), (0, 1)),
    ((2, 0),),
)
priors = tuple(
    (
        node,
        p.XGBoostParameterPrior(
            p.PopulationXGBoostPlan(rows=8, input_width=width, output_width=1),
            version="population-xgboost-parameter-prior-v1",
        ),
    )
    for node, width in ((1, 2), (2, 1))
)
graph = p.sample_parameterized_xgboost_population_graph(
    base,
    priors,
    population="support-only",
    seed=28,
    task_id=0,
    parameter_rng=np.random.default_rng(1),
    target_rng=np.random.default_rng(2),
    backend_rng=np.random.default_rng(3),
)
sample = p.generate_task(graph, seed=28, task_id=0)
g.save_group(Path("sampled-population.zip"), [(0, sample)], max_bytes=8 * 1024**2)
```

Construction admits the combined authored graph, worst-case fitted models,
parameter snapshots and replay workspace before copying caller streams. Parameter,
target and backend streams commit together only when the entire graph succeeds.
An error on a later node rolls back all three. Admission estimates are conservative
bounds; they are not measured process RSS.

The explicit `sampled-population-xgboost-graph-v1` format is separate from existing
`population-xgboost-graph-v1` records. Old records keep their serialized identity.
Decoding checks all node/plan bindings, parameter-stream continuity and aggregate
limits before restoring RNG state. It then verifies parameter replay, actual-parent
custody and frozen model replay without native fitting. This verifies internal
record consistency, not cryptographic proof that an external backend was run.

Focused checks cover all twelve graph-family/lifecycle combinations, sequential
actual-parent fitting, source-law draws, JSON and archive replay, request resume,
repeated-row tracing, tampered bindings, resource limits and late-fit rollback.
Raw logs remain ignored under `docs/evidence/issue-28-sampled-population-xgboost/`.

The [automatic TabICL population helper](issue-28-tabicl-population-tree.md) now
calls this composition, retaining realized geometry and per-channel noise scales. This API does not itself reproduce the
complete source root mixture, historical backend defaults or paper task sampler.
Generator composition remains in #28–30; UI/explorer support is deferred to #126.
