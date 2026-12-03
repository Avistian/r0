# Matched interventions over actual fitted batches

`priors.BatchGraphIntervention(source, interventions)` retains a complete
`BatchGraphRecipe` or `TypedBatchGraphRecipe`. The source is the original
fit-and-emit population, not an exported authored graph.

Use the existing explicit `HardIntervention` or `SoftIntervention` records.
Then call `generate_task` or `generate_batch_intervention_pair` with the
source's exact seed and task ID. The recipe is supported by saved generation,
`recipe_from_dict`, causal-pair save/load and `explain_generation`.

```python
from r0.modules import priors as p

# source is a retained numerical BatchGraphRecipe whose node 0 is not a target.
recipe = p.BatchGraphIntervention(
    source,
    (p.HardIntervention(0, channels=(0,), values=(2.0,), location="state"),),
)
pair = p.generate_batch_intervention_pair(
    recipe,
    seed=source.seed,
    task_id=source.task_id,
)
```

## Exact lifecycle

The adapter reuses original root rows, structural innovations, categorical
emission uniforms, target noise/label draws and split identity. It recomputes
descendants with the original frozen functions and pipelines, except for an
explicit soft function replacement. Original function-fit inputs/targets,
converter calibration, pipeline calibration, named decisions and raw stream
snapshots remain in `source`, unchanged.

Source validation reconstructs the original fitting history to verify its
custody. This may execute a fitting backend on the **original fitting data**.
The counterfactual evaluation does not fit functions or recalibrate converters
on the changed parent states. `query_refit: false` describes that distinction;
it does not claim that integrity validation never invokes a fitting backend.

Hard changes apply after the node's original pipeline and structural noise:

| Location | Changed value | Descendant effect |
| --- | --- | --- |
| `state` | Final propagated channels | Descendants recompute; captured readouts stay at their original stage |
| `readout` | Final captured channels | Descendants keep the original propagated channels |
| `state_and_readout` | Both | Both emitted values and descendants can change |

Unselected channels are retained. Disjoint channels/locations may be edited;
overlap, target-node changes and invalid addresses are refused. Soft changes
replace a descendant's exported function with the same input/output geometry.
Root soft changes and noise/exogenous edits are not supported in this slice.
The original function remains available in the source receipt.

Typed batches recompute category emissions using their original fitted
converters and the original uniforms. Category vocabularies, native target
origin and feature schema are retained. Numerical hard clamps cannot overlap
categorical converter channels. Named categorical clamps are explicitly
unsupported; they are not silently converted to latent numerical edits.

Inspection shows bounded original-row tables for original pipeline calibration,
original state, changed state and changed readout. Original pipeline calibration
is privileged fitting data, not a new training input. Source function-fit
receipts remain in the full saved recipe.

## Admission and remaining scope

Only `mode="matched"`, the original seed/task identity, CPU and count one are
accepted. Before original RNG restoration, metadata admission checks source
geometry, addresses, fit/calibration storage and evaluation working budget.
Saved producer values are replay-validated. Failed counterfactual evaluation
leaves the retained source and its snapshots unchanged; this explicit adapter
has no caller RNG to advance.

This does not add automatic intervention sampling, fresh counterfactual
populations, automatic refitting, warmup wrappers, observation wrappers or an
explorer construction button. Existing `continue_batch_graph` already supports
explicit later populations with fresh roots/pipeline parameters/innovations
and retained descendant/converter fits; see
`tests/priors/test_batch_continuation.py`. Those later-pass semantics are not
silently substituted for a matched intervention.

Public tests in `tests/priors/test_batch_graph_intervention.py` cover capture
locations, linear and actual fitted-tree descendants, fixed category converters,
saved pairs and run resume, custody/value tampering, early refusals and failure
without source mutation. The initial test failed because
`priors.BatchGraphIntervention` did not exist. One test comparison was corrected
to compare parsed card JSON rather than insignificant whitespace.

Local qualification on publication parent `489efa24` plus this change:
75 focused cases passed across the new matched-intervention suite and existing
batch-pass, continuation and typed saved-dataset suites. The new suite has
12 cases; the actual fitted-tree saved workflow took 10.72 seconds and remains
outside the fast default manifest. Only the metadata-before-restore refusal
case joins that manifest. Full combined `make check`, training smoke and
evaluation smoke remain pending for integration; no hosted or browser result
is claimed by this backend slice.
