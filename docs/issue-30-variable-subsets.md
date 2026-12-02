# Explicit graph-aware and solvability-aware variable subsets

`generation.select_variable_subsets(source, candidates, plan, seed=...)` selects
**readout-variable subsets of one functional causal graph**. It returns recipes
with the chosen observed node/channel references and unchanged original task row
budget, target and split. This closes the missing variable-level assembly around
[solvability category policies](issue-30-solvability-selection.md).

[LimiX v1 §4.2](https://arxiv.org/html/2509.03505v1#S4.SS2) names graph-aware and
solvability-aware subsampling without specifying the graphical constraint, proxy,
cutoffs or switching law. These implementations of L1.boundary.01–.03 are explicit
r0 adaptations, not recovered source defaults. They accept caller-authored candidate
subsets; the caller owns the proposal distribution and choice between policies.

## Policy and boundaries

`VariableSubsetPlan` requires mode, draw budget, optional graph-hop bound, independent
calibration row/context counts and an optional `SolvabilitySelectionPlan`.

- `random`: uniform permutation without replacement over valid candidate entries.
- `graph-aware`: the same draw among candidates whose every feature node lies within
  the explicit undirected shortest-path bound of some target node. Disconnected
  variables and over-distance candidates remain refused records. This is a declared
  topology constraint, not a d-separation or causal-identification guarantee.
- `solvability-aware`: generate a separate synthetic calibration episode for each
  valid candidate and call the existing public `probe_learning_curve`. Use its
  retained context-fold losses with the explicit three-category policy. A graph-hop
  constraint can optionally restrict these proposals too.

Calibration uses a separate keyed seed, fixed task ID and declared rows/context,
with the same underlying graph and root/noise streams across subsets. It does not
use the selected recipe's eventual training episode or query labels. Changing the
original task's row budget/context/split does not change probe reports. The source
identity still records those original controls for replay. Classification task
controls remain explicit; this module does not infer a target domain from values.

Subsets may have different widths. Direct target channels, duplicate references,
invalid channels and unsupported geometries are refused with reasons. Repeated
identical *candidate entries* remain repeated proposals and can bias sampling;
they do not establish extra diversity. Graph distance ignores edge orientation
only for this named constraint; generated structural equations retain direction.

At most32 candidates,64 variables per subset,32 requested selections and1024
calibration rows are admitted. Aggregate state cells, source parameters and learner
fit rows/cells are checked before probing. Runtime generation/probe failures remain
`probe-failed` records; missing folds and undefined relative skill remain in the
full shared-probe and category receipts. Unfilled categories or exhausted candidates
are not rerolled. Cost records count requested/probed candidates and conservative
state cells; they are not measured memory or production throughput.

## Use the selected recipes

```python
from r0.modules import generation as g

plan = g.VariableSubsetPlan(
    mode="graph-aware",
    draws=2,
    max_graph_hops=2,
    calibration_rows=96,
    calibration_context_rows=64,
    solvability=None,
)
receipt = g.select_variable_subsets(source, candidate_references, plan, seed=4)
selected = receipt.selected_recipes(source)
```

Pass any selected recipe to the existing `RunRequest` offline or online interfaces.
The selection itself does not acknowledge consumption or train a model. Retain all
candidate records and inspect `unfilled`. `verify_variable_subset_selection`
recomputes the bounded policy against the original source/candidates/plan/seed and
rejects changed receipts; solvability replay explicitly reruns learner fits.

## Independent finite witness

[Summary](examples/variable-subsets/summary.json) comes from
`scripts/verify_variable_subsets.py`, which freezes a literal graph0→2→3 with isolated
node1. An independent enumerated-path oracle expects distances2,undefined,1 from
feature nodes0,1,2 to target3. Five proposals include target reuse and an invalid
node; every policy retains all five. Graph-aware sampling selects node2 and leaves
two draws unfilled; random selects all three valid features. Solvability retains
all three actual shared-probe reports, independently recomputes scalar skill and
leaves unsatisfied category requests explicit. Every selected recipe is generated,
saved/reloaded and compared with an online stream. No training update occurs.

The complete packet `/tmp/issue29-variable-subsets-witness` retains manifest,
all policy/probe receipts, selected archives and implementation/driver hashes.
Nine focused tests cover path arithmetic, disconnected/random behavior, original
row-budget invariance, archive/online transport, replay tampering, invalid controls
and insufficient context. This finite witness is not a whole-source sampling-law
or downstream training-benefit claim.
