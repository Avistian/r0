# Actual-batch graph execution

`sample_batch_graph_pass` constructs and executes a numerical DAG using one
original row population throughout. Roots retain their generated base rows and
transformed outputs. Each descendant fits its function on its parents' final
states from that pass, then fits its pipeline on its own actual function output.
No independent ancestor population is substituted.

The returned `BatchGraphPass` contains plans, the shared named registry, all fitted
mechanisms and preprocessing, original row IDs, final states, captured readouts,
raw draws and four initial/final RNG snapshots. `inputs` selects observed readouts;
`scores` selects target readouts. Wrap the pass in `BatchGraphRecipe` to produce a `TrainingTask` with the shared
regression/classification target adapters, episode splits and dataset archives.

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
checked. Categorical execution is available through the [typed batch API](issue-28-typed-batch-graph.md).
[Subsequent passes](issue-28-batch-continuation.md) retain first-fit state, and
[warm-up recipes](issue-28-warmup-datasets.md) emit a fresh second population.
Latest-head full-suite and 100M acceptance are not claimed.


## Generate, save and resume a dataset

After the example above, bind the retained population to one dataset identity:

```python
import json
from pathlib import Path
from r0.modules import generation

recipe = priors.BatchGraphRecipe(result, seed=31, task_id=9)
task = priors.generate_task(recipe, seed=31, task_id=9)
assert priors.validate_batch_graph_task(task) == recipe
run = generation.RunRequest(recipe, seed=31, start=9, count=1, max_seconds=30, max_bytes=8_000_000)
Path("batch-request.json").write_text(json.dumps(asdict(run)))
```

Run the saved request with `r0 generate --config batch-request.json --out batch-run`.
Repeat that exact command to resume: the archive receipt identifies the completed
population, so the second invocation attempts zero new datasets. Keep both the
request and output directory on persistent storage when running in Colab.

For binary or multiclass output, set the task type/classes and reserve the target
score channels in the graph request before sampling the pass. Generation uses the
shared task adapter; it does not claim to reproduce an upstream label discretizer.
Saved tasks can be loaded with `generation.load_group`, validated with
`priors.validate_batch_graph_task`, and inspected without the explorer using
`priors.explain_generation(task, [15, 0, 15])`. Trace indices refer to original
population rows and preserve ordering and repeated selections.

A retained pass is one fixed population. Its seed/task ID, CPU execution and
`count=1` are enforced before replay. Changing the outer ID or increasing count
cannot turn the same rows into independent datasets. New independent datasets
require independently sampled graph passes; use the construction configuration
below. The retained-pass example is not a 100M campaign configuration.
Producer validation rejects changed predictors, scores or targets before archive
commit. Focused dataset evidence lives under the gitignored directory
`docs/evidence/issue-28-batch-graph-datasets/`.


## Independent populations in a resumable run

```sh
r0 generate --config configs/generation/actual-batch-graph-cpu.json --out batch-campaign
```

This small configuration generates three independently drawn populations, with
one dataset per archive group. Run the same command against the same directory
after an interruption. Completed groups are verified and skipped; unfinished
groups are regenerated deterministically from their task IDs. An interrupted
attempt can leave an unreceipted ZIP. Iterate `data-*.json` completion receipts
and load their corresponding `.zip` files; `load_group` rejects unreceipted files.

The `actual-batch-graph` construction controls contain a `JointGraphRequest`,
`pipeline_prior`, and optional `composition` (null for a joint function rather
than a parent composition). Four private streams derive from the construction
seed, run seed and task ID. Worker order, previous failures and restart position
do not advance another dataset's streams. The archive retains the realized pass,
including actual fit populations and stream snapshots. The run configuration
retains the construction controls; producer admission reconstructs the expected
pass to reject output from a different seed or task.

The example fixes graph structure, geometry and family choices for a reproducible
smoke run. Broader catalogs can be selected through the request's function/root
priors, numerical pipeline prior and parent composition controls. This numerical construction keeps topology and geometry explicit. The typed
batch API samples topology/geometry and supports categorical converters; the
continuation API and warm-up recipes support subsequent passes. These examples
do not establish 100M coverage or throughput. Replay and admission currently reconstruct
passes repeatedly; profile that cost before a large campaign.
