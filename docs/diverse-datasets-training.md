# Sample diverse datasets and connect a training loop

Use one `RunRequest` for offline generation and `OnlineDatasetStream`. The runnable
[CPU walkthrough](../scripts/diverse_training_walkthrough.py) builds a five-component
portfolio, saves 12 datasets, resumes without generating duplicates, checks online
replay against the archives, and measures one context-only learning curve. It does
**not** train a model. The generic adapter pseudocode below remains illustrative. The shared
[`r0 train` path](training.md) now connects eligible online sources to the tiny
learner, optimizer and consistent training checkpoints.

## Run the bounded example

From an environment prepared with the repository's [setup instructions](../README.md):

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/diverse_training_walkthrough.py \
  --out /tmp/r0-diverse-example
```

Choose a new output directory. The script refuses an existing directory to preserve
its evidence. Inside that directory, `saved/` is resumed with the identical request;
`request.json`, `curve.json`, `stream-state.json` and `summary.json` retain the controls
and results. Reopening an existing generation run yourself uses
`g.run_generation(request, same_saved_directory)` with unchanged request and revision.
A changed seed or configuration is a new run, not a resume.

## Choose diversity explicitly

The example's `build_request()` uses these **authored r0 weights**, not paper mixture
weights or a claim that the portfolio covers every generator:

| Component | Weight | Features | Task | Regime |
| --- | ---: | ---: | --- | --- |
| Sampled polynomial | 3 | 4 | Regression | Noise ratio 0.1 |
| Sampled polynomial | 2 | 8 | Regression | Noise ratio 2 |
| Sampled periodic | 2 | 4 | Binary | Separation 2 |
| Sampled polynomial | 2 | 8 | Multiclass, 3 classes | Separation 1 |
| Direct forest | 1 | 2 | Regression | Explicit default forest plan |

Every dataset has 128 rows, 96 context rows and 32 query rows. The sampled families
vary their supported mechanism controls while preserving the task envelope. Read
the realized recipe and mechanism receipts to see what was actually drawn. A noise
ratio or separation is a parameter, not a measured hardness label.

`categorical_source_request` chooses a component for each global task ID using
integer relative weights. Twelve draws need not contain all five components; rare
valid components may be absent. To require a finite allocation, use `CoveragePlan`
with `CoverageStratum.minimum` and inspect `coverage_allocations(plan)`. Quotas count
requested datasets; failures or rejection do not magically become accepted coverage.
The [campaign guide](generation-campaign-guide.md) describes that workflow.

Record the source revision, complete request, seed, selector seed and global task
interval. Here `seed=41` controls the episode stream and `selector_seed=13` controls
the source selector. Component construction seeds are retained separately. Changing
only a worker count preserves identities; changing a seed, recipe, split or task ID
can change the generated task. Keep training and validation source identities disjoint.

A new table does not necessarily mean a new mechanism. Frozen causal recipes or
realized fitted trees may draw new rows through the same graph/weights/tree. The
example uses `require_fresh=True`, sampled-family requests and fresh direct-forest
requests. For supported graph constructors, `per_task_construction(construction)`
explicitly requests new mechanism draws. This admission contract does not prove
that two outputs differ or that a task is useful. A fixed mechanism is appropriate
for controlled interventions or repeated sampling when named as such. The public
recipe catalog is broader than the `require_fresh` mixture whitelist: a declared
source family is not automatically admitted to that opt-in mixture contract.
Use its documented standalone saved/online path when the whitelist does not admit it.

## Offline: retain and load successful datasets

```python
from r0.modules import generation as g

summary = g.run_generation(request, output_directory, workers=1)
print(summary.completed, summary.failed, summary.pending)
for archive in sorted(output_directory.rglob("data-*.zip")):
    for task in g.load_group(archive):
        inspect_task(task)  # Your inspection or model adapter.
```

`load_group` returns validated `TrainingTask` objects with inputs, targets, context
and query indices and source identity. Archive file counts are not dataset counts.
Inspect the run's failure records as well as successful archives. The walkthrough
requires all 12 requested IDs to complete and verifies distinct saved source IDs;
it never rerolls failures until a desired-looking portfolio appears.

Each request has time/byte limits. Time is checked between work units, not a hard
preemptive kill of a running numerical operation. One worker bounds concurrency;
it is not a measured peak-memory or throughput guarantee. Start small and measure
representative generation plus learner costs before increasing rows, features,
forest size, worker count or training scale.

## Online: acknowledge consumption and resume consistently

```python
from r0.modules import generation as g

state = None if checkpoint is None else g.OnlineStreamState.from_dict(checkpoint["stream"])
with g.OnlineDatasetStream(request, workers=2, state=state) as stream:
    for item in stream:
        inspect_task(item.task)
        stream.acknowledge(item.task_id, used_for_training=False)
        save_inspection_cursor(stream.state_dict())
```

This inspection example explicitly acknowledges a skip, so its trained counter
stays zero. Fetching or prefetching does not consume a dataset. An item yielded
without acknowledgement reappears after reopening from the last saved state; the
runnable walkthrough checks this with one worker before interruption and two after.
Use one consumer/coordinator per rank and checkpoint. Keep rank/world-size fixed
on resume; worker-count changes are supported.

`item.accepted_by_source` is `False` for a retained exhausted candidate, `True` for
source acceptance, or `None` when no supported source acceptance contract exists.
Acceptance does not prove useful training signal. Keep failed, exhausted, rare and
unavailable cases in the denominator. A deliberate skip needs a recorded reason
and `used_for_training=False`; never acknowledge an exhausted candidate as trained.
A producer exception leaves its identity unresolved and remains available through
`stream.failure`. Do not silently substitute another task.

## Measure learnability using context only

```python
protocol = g.LearningCurveProtocol(
    train_sizes=(16, 32),
    validation_rows=16,
    repeats=2,
    max_rows=128,
    forest_trees=8,
    forest_depth=4,
)
report = g.probe_learning_curve(task, protocol)
```

The same public interface accepts a saved or online `TrainingTask`; the walkthrough
checks exact report equality. Constant, linear and forest probes fit and validate
within context folds. Task query labels do not select, tune or filter the task.
Keep unavailable folds and missing-class/insufficient-context reasons visible.
Read the loss definition: classification error is not AUROC, and bounded regression
loss is not raw R². Compare the full curve, constant baseline and regime, not just
a single score or an arbitrary global cutoff.

High linear skill can indicate an easy linear task. Better nonlinear-probe skill
can demonstrate usable nonlinear signal at that budget. Poor skill from both can
also reflect too little context, unsuitable probes or a near-independent regime;
it does not prove irreducible noise. For example, the finite
[GP lengthscale diagnostic](https://github.com/Avistian/r0/pull/181) distinguishes
32-feature lengthscale-1 stress controls from more learnable lengthscale-8 profiles
under its explicit budget. Do not silently change generator defaults or discard
valid hard/rare cases based on this finite evidence.

## Adapt to a real training loop

The following is **pseudocode**, not an implemented trainer. Define the adapter,
model, task-specific loss and atomic checkpoint writer for your architecture.
Inputs can have different widths, class counts and target semantics. An adapter
must preserve feature/schema identities, context/query partitions and categorical
handling; do not concatenate heterogeneous targets as if they shared one loss.

```text
restore model, optimizer, scheduler/scaler, training RNGs and stream state together
open stream with the restored request, partition and state
for each item:
    if an explicit policy says to skip:
        persist the reason and source identity
        acknowledge(item.task_id, used_for_training=False)
    else:
        batch = adapt(item.task)  # Include context X/y and query X; preserve masks.
        prediction = model(batch.context_x, batch.context_y, batch.query_x)
        loss = task_specific_loss(prediction, batch.query_y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        acknowledge(item.task_id, used_for_training=True)
    atomically checkpoint model/optimizer/scheduler/scaler/RNGs + stream.state_dict()
```

Query labels are training supervision here; they remain excluded from this
walkthrough's selection and context-only difficulty probes. Separately named
source quality filters may use full synthetic tables; this walkthrough does not
activate those policies. Acknowledge only after the optimizer
update succeeds. If the process crashes before a consistent checkpoint is committed,
restore the old model **and** old stream cursor so the uncommitted update is replayed.
Saving only the cursor can lose training work; saving only the model can duplicate
updates. With gradient accumulation, acknowledge a dataset only when the update
that consumed it is committed, or design a checkpoint that also retains all pending
accumulation state. The stream supports one outstanding item, so a simple first
integration uses one optimizer update per dataset.

The retained [CPU run summary](examples/diverse-training/summary.json) records 12/12
completed datasets, zero newly attempted on resume, 12 archive/online matches and
zero trained datasets. The tested walkthrough verifies generation, archive/online equality, cursor replay
and shared context probes on CPU. Model-adapter correctness, GPU training, downstream
benefit, hosted durability and production throughput remain NOT_MEASURED.

## Choosing profiles from measured evidence

The [fresh 540-task screen](https://github.com/Avistian/r0/pull/233) supplies exact
finite profile configurations, task-ID ranges, noise levels, per-task metrics and
all failures. Its 504 authored tasks produced 18 cells with excess evidence under
context-only probes, 16 learnable without demonstrated excess and eight unresolved.
The qualified TabICL-shaped reference remained incomplete (23/36 reports).

Use those configurations as explicitly declared candidate mixture components,
not optimal weights or intrinsically hard tasks. Do not silently drop valid weak
or unresolved samples from a claimed source prior. The per-cell intervals are
exploratory, not simultaneous confidence bounds or independent post-selection
validation; downstream training benefit has not been measured. Keep the saved
manifest and distinguish a frozen mechanism from newly sampled mechanisms when
implementing the training loop above.

## Add explicit GP and categorical profiles

The raw PFN GP binding supports the disclosed fixed RBF and Gamma Matérn profiles.
Both preserve output variance instead of normalizing it away. Start with the
bounded constructor below, then use the same offline and online loops above:

```python
from r0.modules import priors as p
from r0.modules import generation as g

controls = p.LinearRecipe(rows=16, context_rows=8, features=2, signal_features=2, active_features=2)
gp = p.PFNGPHyperpriorRecipe(
    controls,
    p.InputDistribution(distribution="uniform"),  # Explicit authored input law.
    prior="gamma-matern52",  # Or "fixed-rbf".
)
request = g.RunRequest(gp, seed=7, count=2, group_size=2, max_seconds=120, max_bytes=16_000_000)
```

[GP binding and retained witness](https://github.com/Avistian/r0/pull/249) documents covariance units and
numerics. The tiny Gamma shape produces many near-zero noise variances. Log-space
sampling preserves them; an unrepresentable noise standard deviation is recorded
as a numerical zero-noise limit, never silently replaced or resampled. Near-zero
noise does not prove a task is easy. These standalone GP requests generate fresh
finite joint draws; the general `require_fresh` mixture whitelist is a separate
admission contract and is not expanded by this PR.

For declared categorical targets, wrap a regression source with
`PaperClassBoundaryRecipe(base, classes=4, replacement=True, fit_scope="population")`.
It samples actual target rows as boundaries and permutes the declared class labels.
For categorical features, attach an ordered observation request:

```python
plan = p.PaperCategorizationPlan(
    profile="p1",
    columns=(0, 1),
    cardinalities=(3, 5),
    fraction=(1.0, 1.0),
    shuffle_fraction=(1.0, 1.0),
    fit_scope="population",
    replacement=True,
)
observation = g.OrderedObservationRequest.from_sequence(
    p.ObservationSequence((p.PaperCategorizationObservationStage(plan),))
)
request = g.RunRequest(
    p.PaperClassBoundaryRecipe(controls, 4, True, "population"),
    seed=13,
    count=2,
    group_size=2,
    max_seconds=120,
    max_bytes=16_000_000,
    observation=observation,
)
```

The P1 profile has a 20% table gate: two requested tasks may contain no converted
feature table. Keep those valid outcomes. The M2 profile converts its declared
selected columns every table and requires fraction `(1, 1)`. Counts, inclusion,
shuffle and replacement policies remain explicit authored controls; these examples
are not complete paper priors. Population fit is a synthetic generation policy;
choose the separately named context policy when fitting boundaries only on support
rows. Missing/absent classes remain declared instead of being forced into every table.
The [categorical binding witness](https://github.com/Avistian/r0/pull/252) uses actual authored network and
Mitra tree sources and checks all saved/online outcomes.

These bindings add source operations, not evidence of downstream training benefit.
The fresh screen above found excess probe evidence in **18 of 42 authored cells**;
its other cells and incomplete reference remain part of the denominator. This is
exploratory evidence under those budgets, not a universal hard-enough designation.
TFM training advantage remains **NOT_MEASURED**.

The [finite A1/LimiX profile witness](https://github.com/Avistian/r0/pull/266)
also demonstrates local linear/quadratic native catalogs and explicit graph,
reducer and observation compositions through saved/online paths. Its 18 tasks
verify finite equations and delivery; they do not establish full source catalog
coverage, useful difficulty or model-training benefit.
