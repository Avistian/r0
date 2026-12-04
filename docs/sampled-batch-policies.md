# Random hard interventions from actual batch reference values

`BatchInterventionPolicyRequest` declares the retained numerical or typed batch
source, numerical `InterventionPolicyLocation` addresses, eligibility and an
explicit count or fraction. `sample_batch_intervention_policy` takes injected
selection and value RNGs and returns a `SampledBatchPolicy`.

```python
import numpy as np
from r0.modules import priors as p

# source is a retained batch; node 0 is an eligible non-target numerical node.
request = p.BatchInterventionPolicyRequest(
    source,
    (p.InterventionPolicyLocation(0, channels=(0,), location="state"),),
    count=1,
)
policy = p.sample_batch_intervention_policy(
    request,
    selection_rng=np.random.default_rng(11),
    value_rng=np.random.default_rng(13),
)
pair = p.generate_sampled_batch_policy_pair(
    policy,
    seed=source.seed,
    task_id=source.task_id,
)
```

Eligibility defaults to the distinct addressed nodes in declared order. An
injected random permutation selects `count` nodes, or
`ceil(fraction * eligible_count)` when count is omitted; the default fraction
is 0.05. Every declared location on a selected node is changed. Unsupported
addresses, target nodes, overlaps and excessive counts fail explicitly.

Each selected channel uses a uniform quantile between the minimum and maximum
of the **verified original full batch**. Bounds are never recomputed after an
upstream selected intervention:

| Requested location | Retained bound reference |
| --- | --- |
| `state` | Original final propagated state |
| `readout` | Original captured readout |
| `state_and_readout` | Original final state; the same sampled value changes both |

Every bound records its `reference_stage`. The distinction matters because
actual batch readouts can be captured before structural noise and importance
weighting. The sampler uses stored, replay-validated values rather than an
independently generated calibration population or authored placeholder.

The full original source, selected nodes, bounds, explicit hard changes, raw
permutation/quantile draws and initial/final RNG snapshots survive saved
replay. Saved pair cards and inspection expose JSON-native bound tables.
Construction is atomic across the two distinct caller generators: admission
and snapshot failures leave both states unchanged. Saved decoding checks
receipt shape, stream custody, bounds geometry and budgets before source RNG replay,
then verifies the full original construction and exact sampling replay.

The result uses the [matched batch adapter](matched-batch-interventions.md).
Original fits, converter calibration, row identity, innovations, categorical
uniforms and target/split draws are retained. The source fitting history is
reconstructed for validation; the counterfactual pass does not refit changed
parents. Typed native outputs keep their original vocabularies and schema.

Constant or weak outcomes remain valid results and are not filtered. A hard
causal intervention is not evidence that a task is difficult for a learner.
This adds no sampled soft laws, categorical clamps, independent bounds,
fresh populations, refitting or explorer construction controls.

Qualification uses public request/sampling/generation/save/replay seams in
`tests/priors/test_sampled_batch_policy.py`, including different actual state
and readout references, all three numerical locations, typed native output,
count/fraction selection, original bounds under simultaneous changes, constant
outcomes, source/bound tampering, early refusal and caller RNG preservation.
Initial tests failed for the missing request API. A real saved-pair failure
then exposed tuple-valued bound tables; comparison receipts now use JSON
lists, and the same saved workflow passes.

Local qualification on parent `ea4a5a6e` plus this change: 21 focused cases
passed across the sampled and matched policy suites (20 combined cases plus
the added fraction/original-reference case). Nine cases are new. The typed
saved pair took 4.89 seconds; only the metadata-before-restore case joins the
fast default manifest. Full combined `make check`, training smoke and
evaluation smoke remain pending for integration. No new browser, hosted or
downstream training result is claimed.
