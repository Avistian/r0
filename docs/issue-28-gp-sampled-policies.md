# Sampled interventions on GP-root graphs

`sample_gp_intervention_policy(source, request, selection_rng=..., value_rng=...,
calibration_rng=...)` retains the entire GP-root source, including independent
calibration and continued-query history. The request is a
`TypedInterventionPolicyRequest` whose `base` is the source's current authored
graph. Label nodes remain excluded by the typed selection controls.

Numeric hard interventions draw uniform clamps between extrema of an explicitly
retained GP reference population. `source-reference-population` requires the
original seed, task ID and row count. `independent-calibration-r0` draws a separate
reference seed from the calibration stream and constructs a complete GP
population. Reference bounds are separate from the original target calibration:
intervening never refits the target on query rows. Categorical addresses use
explicit vocabulary probabilities. Soft interventions use the request's normal,
uniform, log-uniform or discrete-choice parameter laws.

These controls are explicit r0 policy choices; this interface does not establish
that a particular paper used these exact parameter hyperpriors. Matched mode
retains the original population; population mode generates a separately keyed
population under the same GP law. Functional, native, native-vector and converted
graphs use their existing typed intervention semantics.

The result is accepted by `generate_task`, recipe JSON decoding, and guarded
`RunRequest` generation. It represents one retained source task: use CPU, the
original seed/task ID, and count 1. Sample new sources and policies for new tasks;
replaying a retained recipe does not create independent source datasets.

`generate_gp_policy_pair(policy)` returns the original and intervened tasks with
a comparison card. The after task retains the complete sampled-policy recipe.
`compare_gp_policy_pair` verifies both tasks, the complete original source,
fixed splits and calibration, and reports population IDs and target changes.

`validate_gp_policy_task(task, limits=policy.limits)` explicitly replays policy
selection, reference populations, clamps/parameters and output tensors. ZIP
loading verifies archive custody; call this semantic validator when replay proof
is required. `explain_generation(task, indices, limits=...)` uses original row
indices and retains the policy card alongside the underlying structural trace.

All three outer streams commit together only after successful realization.
Metadata and prospective workspace admission precede source replay. Sequential
reference and intervention phases reserve retained metadata for both populations
and check each transient workspace separately. Caller limits cannot be enlarged
by a serialized recipe. Corrupted output receipts are rejected against full replay.

Validation is recorded under the gitignored
`docs/evidence/issue-28-gp-sampled-policies/`. Focused checks do not establish
whole-issue completion, full campaign coverage, or 100M-scale performance.

## Minimal retained policy

```python
import numpy as np
from r0.modules import priors as p

population = p.realize_gp_columns(p.GPColumnRequest(rows=16), seed=47, task_id=59)
task = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
root = p.FunctionalCausalNode(
    (),
    p.FrozenLinearFunction(((1.0, 0.0), (0.0, 1.0))),
    p.JointRootBase("gaussian", 2),
)
child = p.FunctionalCausalNode((0,), p.FrozenLinearFunction(((2.0, -1.0),)))
base = p.FunctionalCausalRecipe(task, (root, child), ((0, 0), (0, 1)), ((1, 0),))
source = p.GPRootDAGRecipe(population, base, (p.GPRootBinding(0, (0, 1)),))
request = p.TypedInterventionPolicyRequest(
    base,
    (1,),
    (p.InterventionPolicyLocation(0, channels=(0, 1)),),
    eligibility=(0,),
    count=1,
    mode="matched",
    reference_rows=16,
    reference_seed=47,
    reference_task_id=59,
    bounds_lifecycle="source-reference-population",
)
policy = p.sample_gp_intervention_policy(
    source,
    request,
    selection_rng=np.random.default_rng(1),
    value_rng=np.random.default_rng(2),
    calibration_rng=np.random.default_rng(3),
)
generated = p.generate_task(policy, seed=47, task_id=59)
p.validate_gp_policy_task(generated, limits=policy.limits)
```
