# Actual-batch graph execution

`sample_batch_graph_pass` constructs and executes a numerical DAG using one
original row population throughout. Roots retain their generated base rows and
transformed outputs. Each descendant fits its function on its parents' final
states from that pass, then fits its pipeline on its own actual function output.
No independent ancestor population is substituted.

The returned `BatchGraphPass` contains plans, the shared named registry, all fitted
mechanisms and preprocessing, original row IDs, final states, captured readouts,
raw draws and four initial/final RNG snapshots. `inputs` selects observed readouts;
`scores` selects target readouts. These are graph outputs, not yet a complete
`TrainingTask` with target adapters, episode splits and dataset-archive integration.

```python
from dataclasses import asdict
import numpy as np
from r0.modules import priors

functions = priors.JointFunctionPrior(
    functions="lin", matrix=priors.JointMatrixPrior(families=("gaussian",))
)
request = priors.JointGraphRequest(
    task=priors.LinearRecipe(
        rows=16, context_rows=8, features=1, active_features=1, signal_features=1
    ),
    parents=((), (0,)),
    widths=(2, 1),
    observed=((0, 0),),
    target=((1, 0),),
    calibration_rows=16,
    root_prior=priors.JointRootPrior(families=("gaussian",), function=functions),
    function_prior=functions,
)
result = priors.sample_batch_graph_pass(
    request,
    pipeline_prior=priors.JointPipelinePrior(gaussian_noise=True),
    named_rng=np.random.default_rng(114),
    raw_rng=np.random.default_rng(115),
    calibration_rng=np.random.default_rng(116),
    fit_rng=np.random.default_rng(117),
)
assert len(result.inputs) == len(result.scores) == 16
assert priors.batch_graph_pass_from_dict(asdict(result)) == result
```

## Row and execution contract

`request.calibration_rows` must equal `request.task.rows`; the API rejects a
mismatch instead of silently changing fit geometry. Readouts must reserve distinct
leading channels of each node, matching numerical converter allocation. Widths,
DAG structure and readout locations are explicit. The shared sampler rejects
incompatible catalogs using the same named preference; root and child catalogs
cannot silently fork that scope.

Within a node, the order is function output, fitted standardization/channel
importance/L2, converter capture and state, Gaussian structural innovation, then
node importance. Captures retain their declared historical/corrected semantics.
Descendants consume final states, including innovation and importance. The raw
ledger identifies each node's draw interval and structural-noise matrix.

All eight source function families and the four TabICLv2 parent aggregations use
the existing numerical kernels. A parent composition fits each member to the
corresponding slice of the same actual parent matrix. Other supported composition
catalogs retain their separate source/extension labels. No retry, graph replacement
or independent fit is introduced when construction fails.

The prior selects preprocessing and Gaussian noise. `request.noise` and
`request.authored_pipelines` must be empty: accepting simultaneous settings would
make precedence ambiguous. Non-Gaussian innovation and typed categorical pipeline
extensions are not yet integrated into this batch-pass API. Existing independent
and authored graph APIs remain available.

## Replay, limits and remaining delivery

Whole-graph function admission is extended with retained pipeline populations,
state/readout arrays and replay copies before raw construction. The raw ledger is
bounded by the remaining aggregate allowance. All four caller streams publish
only after every node and retained-record check succeeds. A failure during a later
node restores earlier draws as well as named choices.

Decoding admits metadata, declared limits and original row geometry before
restoring RNGs, then reconstructs and compares the complete pass. Changed parent
states, captures, fit populations, raw records or final snapshots reject. This
proves custody of one pass, not statistical quality or full upstream RNG identity.
Root base draws still use the explicitly supplied calibration-named stream; those
retained rows are the actual batch, not a discarded calibration population.

Focused evidence is gitignored under `docs/evidence/issue-28-batch-graph-pass/`.
It checks all eight function families, four source reductions, local/meta/global
named modes, alternative RNG engines, exact parent-fit and capture/noise order,
late-failure rollback and tampered payloads. The runnable example above is also
checked. Complete dataset generation/save/resume integration, categorical batch
converters and subsequent-pass redraw with retained first-fit state remain open.
Latest-head full-suite and 100M acceptance are not claimed.
