# Nested sampled intervention policies

`priors.sample_intervention_chain(parent, request, basis=..., selection_rng=...,
value_rng=..., calibration_rng=...)` appends one sampled typed policy. `parent`
is an ordinary causal recipe or a retained `InterventionChain`; `request` is a
`TypedInterventionPolicyRequest`. The supplied request provides sampling controls;
its base is rebound to the selected basis. Its task controls must match the origin.

The chain retains one immutable origin, ordered contextual policy receipts and
an identity link to each immediate parent. Receipts contain complete initial and
final streams, selected nodes, bounds, reference draws and realized operations.
A contextual receipt is replayable only together with its chain prefix. It is
not a standalone `SampledTypedInterventionPolicy` archive.

## Basis and ordering

- `basis="origin"` samples parameters and reference bounds against the origin.
- `basis="current"` uses the actual parent graph, including earlier hard clamps.
- Both apply the resulting operations to the immediate parent. Origin basis
  does not reset earlier changes.
- Later numeric parameter groups replace the same addressed group. Unselected
  groups remain from the parent, including when a later law uses origin basis.
- Hard numerical clamps use node, state/readout location and channel as their
  address. `state_and_readout` writes both locations. Later matching writes win;
  disjoint writes remain. Existing stage semantics still apply: a state change
  preserves an earlier converter capture, and explicit readout cuts take priority
  over implicit uncaptured readouts.
- Native category clamps address the node; vector clamps address a logical
  variable. Converted category clamps address the named converter atomically:
  the latest operation replaces its category and capture/representation scope.
- Soft parameter edits never erase hard clamps. A fully clamped equation can
  remain bypassed even after its stored function changes.

`matched` retains the parent's effective population; `population` selects the
explicit population identifier in that step. Reusing an identifier deliberately
reuses its keyed population. Original row positions, context/query split and task
controls remain fixed. Source-reference bounds use the complete retained row count
and the explicitly supplied reference seed/task ID; pass the generation seed/task
ID when the reference must be the same population. Independent reference bounds
use their separately addressed calibration stream. Neither pathway reads query
labels. Functional target normalization always uses the original independent
calibration source. Frozen function parameters/calibrations remain unchanged
unless an admitted parameter law explicitly addresses an editable group.

## Generation and replay

```python
import numpy as np
from r0.modules import priors as p

# base is an ordinary functional/native/vector/converted causal recipe.
request = p.TypedInterventionPolicyRequest(
    base,
    label_nodes=(1,),
    locations=(p.InterventionPolicyLocation(0, channels=(0,)),),
    eligibility=(0,),
    count=1,
    mode="matched",
)
first = p.sample_intervention_chain(
    base,
    request,
    basis="origin",
    selection_rng=np.random.default_rng(1),
    value_rng=np.random.default_rng(2),
    calibration_rng=np.random.default_rng(3),
)
second = p.sample_intervention_chain(
    first,
    request,
    basis="current",
    selection_rng=np.random.default_rng(4),
    value_rng=np.random.default_rng(5),
    calibration_rng=np.random.default_rng(6),
)
task = p.generate_task(second, seed=10, task_id=20)
```

The example's numerical location is for functional graphs; native/vector and
converted categorical locations use their existing explicit typed addresses.
Serialize with `dataclasses.asdict`, restore with `p.recipe_from_dict`, and use
`generation.RunRequest(second, ...)` for the existing saved generation pipeline.
JSON decoding admits the entire record before replay and compares every contextual
receipt against prefix-bound regeneration. Limits cap metadata and reference
sampling; there are at most 16 steps. Rejected appends do not advance caller RNGs.

## Current boundary

Supported CPU sources are authored functional v1/v2 (including independent target
normalization), native, native-vector and converted causal recipes. Existing
frozen functions, including sampled convolution custody inside these recipes,
remain retained. A parameter path must address the chosen basis: once a sampled
convolution becomes authored, a current-basis path uses its authored shape;
origin-basis paths still address the retained sampled envelope.

GP-root, fitted/population graph envelopes, sampled graph envelopes, observation
wrappers, full-hyperprior recipes and environment mixtures are explicitly rejected
as chain origins. They need source-specific adapters; this slice does not claim
those nesting gaps are closed. There is no explorer UI or GPU claim here.
