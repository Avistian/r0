# Explicit multi-objective selection of task designs

`select_descriptor_tasks(candidates, plan, seed=...)` selects among complete
`FunctionalCausalRecipe` designs. It keeps descriptors for every proposed
candidate, Pareto layers, weighted scores, ordered indices and selected indices.
It does not select arbitrary columns from one matrix or alter a generator default.
Selected candidates remain ordinary recipes accepted by generation, archives and
online streams; retain the selection receipt beside those task archives.

[LimiX-2 v1 §4.4](https://arxiv.org/html/2609.17488v1#S4.SS4) describes selection
of candidate tasks using subgraph structure and feature redundancy. It does not
specify the exact descriptors, objective directions, weights or ranking policy.
The implementation below is an **explicit r0 adaptation for L2.boundary.01**.
Those source details remain UNKNOWN; this is not a reconstruction of its training
mixture or a claim that selection improves learning.

## Authored descriptors and ranking

The four available attributes, in stored order, are:

1. `subgraph-edge-density`: edges in the ancestor closure of feature and target
   readouts, divided by `n(n−1)/2`. A one-node closure has density zero.
2. `normalized-longest-path`: maximum parent-path edge count divided by `n−1`,
   zero for one node. Parallel channels share their structural node.
3. `mean-absolute-feature-correlation`: mean absolute Pearson correlation over
   distinct observed feature pairs on independent synthetic calibration rows.
   Target values never enter this statistic. Fewer than two features gives zero.
4. `constant-feature-fraction`: fraction of observed calibration columns with
   exactly zero centered norm. Constant-feature correlations are defined as zero;
   the separate constant fraction makes this convention visible rather than
   claiming that constants are informative nonredundant features.

`TaskDescriptorPlan` requires the caller to choose at least two distinct
objectives, a minimize/maximize direction for each, positive weights, positive
scales, selection count and calibration-row count. There are no inferred paper
weights. Selection orders nondominated Pareto layers first, then descending
`sum(direction × value / scale × weight)` within each layer, then original
candidate index. Equal descriptors and dominated candidates remain in the receipt. Repeating an
identical candidate retains duplicate identities; those copies do not establish
additional generator diversity.
Weights choose tradeoffs within a front; they do not let a dominated candidate
outrank a dominating candidate. The policy does not promise uniform descriptor
coverage, optimal training difficulty or downstream benefit.

```python
from dataclasses import asdict
from r0.modules import priors as p

plan = p.TaskDescriptorPlan(
    count=2,
    objectives=("subgraph-edge-density", "mean-absolute-feature-correlation"),
    directions=("maximize", "minimize"),
    weights=(2.0, 1.0),
    scales=(1.0, 1.0),
    calibration_rows=16,
)
receipt = p.select_descriptor_tasks(candidate_recipes, plan, seed=71)
chosen_recipes = tuple(candidate_recipes[i] for i in receipt.selection.indices)
saved_receipt = asdict(receipt)  # serialize this beside the generated archives
receipt.validate_replay(candidate_recipes)
```

The pure `select_task_descriptors` API also ranks explicitly supplied
`TaskDescriptor` values, with identical admission and retained ranking semantics.
That API does not claim externally supplied descriptors were measured by r0.

## Calibration, custody and admission

Calibration uses fresh fixed synthetic rows through the candidate's frozen graph.
Its stream is keyed by seed and graph identity, separately from episode row streams.
Candidates with the same graph use matching calibration states even when readouts
or task row budgets differ. There is no input argument for task/context/query
labels and no learner fitting. Feature calibration matrices, correlations, constant
indices, ancestor nodes, edge/path counts and complete candidate identities are
retained. Feature scaling before centering prevents finite large magnitudes from
overflowing; final correlation dot-product roundoff is bounded to [−1,1].

The complete proposal set is admitted before any candidate is evaluated: at most
64 candidates, 2–1,024 calibration rows, 65,536 retained feature cells, 1,048,576
graph state cells, 262,144 retained correlation cells, 1,000,000 aggregate graph
parameters and 16,777,216 correlation multiply terms. Each candidate also
passes its existing graph/resource admission. Invalid candidates or numerical
failures abort the selection explicitly; there is no replacement draw or hidden
drop. The initial implementation accepts continuous frozen functional recipes;
native categorical and other recipe types are explicitly refused.

`measured_task_selection_from_dict(json_record, candidate_recipes)` reconstructs
calibration and ranking and compares the complete saved receipt. Changing a
candidate, calibration entry, score, selected index or identity invalidates replay.
The saved task recipe is the selected original recipe; the sidecar receipt binds
why it was selected. This is a fixed caller-driven selection step, not a new
per-task construction mode in the online source dispatcher.

## Independent retained witness

[Candidates](examples/task-descriptors/candidates.json),
[explicit plan](examples/task-descriptors/plan.json),
[full receipt](examples/task-descriptors/receipt.json),
[scalar oracle](examples/task-descriptors/independent-oracle.json) and
[summary](examples/task-descriptors/summary.json) retain three proposed task designs.
All three remain accounted for; indices 2 and 1 are selected. Literal graph counts
and a scalar covariance calculation agree with the recorded descriptors. Both
selected tasks pass archive regeneration, online equality and acknowledged-prefix
resume equality. No tasks were used for training.

```sh
python scripts/run_check.py python scripts/verify_task_descriptor_selection.py \
  --out /tmp/task-descriptor-witness-new
```

Twelve focused tests cover tradeoff fronts, stable duplicate ties, explicit weight
changes, graph counts, independent covariance, constants, row-budget invariance,
aggregate admission, tamper detection and archive replay. The first witness
attempt passed a state dictionary directly to the online constructor and was
rejected; the corrected driver uses the public `OnlineStreamState.from_dict`
record. Historical local failure remains in `/tmp/issue29-task-descriptors.log`;
the completed source-bound packet is `/tmp/issue29-task-descriptors-bound`.
Its summary records production-module hashes, baseline commit and environment;
those hashes identify the implemented selector beyond the driver alone.
