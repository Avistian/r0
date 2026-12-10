# Train the tiny learner and inspect recovery

The accepted scope is [issue 32's specification](specs/0032-training.md). The reference
architecture stays fixed. The trainer learns only from generated query outcomes;
exact posterior answers are diagnostic references, never training targets.

## Local entry points

Use the existing verification environment described in the README:

```sh
python3 scripts/run_check.py r0 train --config configs/ci/smoke.toml --out /tmp/r0-smoke-new
python3 scripts/run_check.py r0 train --config configs/training/controlled.toml --out /tmp/r0-training-new
```

Choose a new output directory. `cpu-smoke` runs 100 overfitting updates, a paired
50-step uninterrupted/resumed run, and failure demonstrations within a shared
256-update/five-minute/2-GiB ceiling. Its learning acceptance remains `NOT_RUN`:
it does not substitute for the three-seed Colab experiment. A failed gate returns
nonzero and keeps the evidence. Do not retry until one passes or relax its threshold.

For an interrupted ordinary `train` invocation, keep the same configuration,
output directory and persisted budget, and add `--resume /path/to/run`. This selects
the latest valid checkpoint and reports any rejected newer candidates. An explicit
`--resume /path/to/step-...` instead requires that exact checkpoint to validate.
Missing budget history is not a new allowance. Checkpoints bind to a unique execution
budget and destination run; another run with identical limits cannot lend its allowance. A changed scientific configuration
requires a fresh run and output directory. Keep both attempt records.

## User-started Colab

[Open the training notebook](https://colab.research.google.com/github/Avistian/r0/blob/issue32-training-design/notebooks/training.ipynb).
The notebook calls the same CLI. Its setup pins an immutable source revision and
preserves CUDA availability. Select a GPU runtime explicitly; a GPU request never
silently falls back to CPU. `colab-verification` has a frozen 3,000-update,
30-minute aggregate allowance, 8-GiB host limit and 75% GPU allocation limit.
Installation time is separate. All stage executions, retries and replayed updates
consume the execution allowance. No agent starts a cloud job or consumes credits.

New ordinary Colab configurations expose `COLAB_HOST_MEMORY_GIB`, defaulting to
8 GiB; the controlled example retains its 256-update/five-minute limits. Host RAM
and GPU allocation are separate. Preserve a resource-stopped run as `INCOMPLETE`;
changed limits require a new run directory, not edits to its saved budget.

The notebook provides editable ordinary experiment controls and separate explicit
cells for training, checkpoint resume, Drive persistence and downloads. To rebuild
a pinned notebook, run `python scripts/build_training_notebook.py --revision <full-sha>`
and then `python scripts/run_check.py ruff format notebooks/training.ipynb`. `/content`
is temporary. Copy the complete run directory, including budget and attempt logs,
when moving working state; a checkpoint alone does not carry an execution allowance.
Drive-mounted storage still requires a hosted recovery walkthrough. Local rename
behavior is not evidence of Drive durability.

Verification packets refuse automatic reruns in an existing manifest directory.
Interrupted packet stages remain `INCOMPLETE`; individual training checkpoints
can be inspected and resumed with their original shared budget through the Python
API. Do not start a fresh packet as an unrecorded extension. A revised acceptance
experiment needs the specification/run-identity revision described in the spec.

## Broader generators

Ordinary JSON training documents accept `sources`, a list of one to three complete
public generation request documents. Each source supplies one episode per update.
The adapter checks training eligibility, acknowledges only after a successful
optimizer update and saves every stream position with the checkpoint. Rejected or
failed source tasks stop the run; no replacement is sampled silently. The CLI
supervisor bounds stalled generation as well as model computation.

Use the [diverse dataset guide](diverse-datasets-training.md) for polynomial,
periodic, forest and categorical mixtures, and the standalone generator catalog
for families not admitted to the mixture whitelist. Existing examples may exceed
the teaching model's caps; change the request or select a supported larger learner
explicitly. Task/feature/shape/weight controls stay editable. Example mixture weights
are authored examples, not paper weights or measured best mixtures.

`configs/training/generated-linear.json` is a small working adapter example. Its
16 rows (8 context/8 query) require the explicitly increased query cap; the trainer
does not truncate a task to fit. `configs/training/diverse.json` records the existing
five-component example with the larger Colab candidate. These ordinary experiments
do not replace controlled-law acceptance or automatically inherit permission to run.

## Inspect the evidence

- `manifest.json`: frozen verification seeds, thresholds, configuration and allocation.
- `run.json`: ordinary training run identity and configuration.
- `budget.json`: physical update attempts and elapsed execution accounting, separate
  from recovered optimizer progress. Replayed work consumes budget. A durable
  heartbeat reserves at most five seconds of active work; after a crash only that
  unmeasured reservation is charged, not disconnected downtime. The CLI kills a
  worker whose lease expires and requests an orderly checkpoint before its hard deadline.
- `attempts/<id>/trace.jsonl`: every step, counts, losses, gradient norm before clipping,
  parameter-update norm, learning rate, checkpoint/resume/failure events.
- `checkpoints/step-*`: immutable JSON/NPZ tensor trees, file hashes and completion
  markers. No pickle. The last two valid working checkpoints are retained; designated
  published artifacts and all attempt records are preserved.
- `overfit-*/overfit.json`, `learning-*/initial.json`, `learning-*/final.json`: actual
  episodes, query identities, predictions, decoded quantiles and paired scores.
- `recovery/recovery.json`, `failures/failures.json`: per-step tensor differences and
  explicit negative controls. The partial-write fixture is labeled as simulated;
  it is not misrepresented as a hosted disconnect.
- `report.json`, `report.html`, `evidence.zip`: machine-readable disposition, plots
  and a downloadable record bundle. Checkpoint binaries are separate from that bundle.

W&B defaults to offline. Online delivery is explicitly selected by the user; entity
and project are configuration settings. Each execution attempt has its own W&B ID,
grouped by the logical run. Tracking failures are visible in local records and do
not erase steps. Checkpoint upload to W&B is disabled; designated published weights
belong in Releases, never git. Local evidence remains authoritative.

The learner cannot represent every exact posterior: duplicating identical context
rows and changing regression normalization statistics expose known limitations.
Oracle errors are measured, not promised to vanish. Three-seed learning, the
shuffled-label advantage and the hosted walkthrough must actually pass before #32
closes. `PASS` for ordinary updates alone establishes none of those claims.

## Approved cooldown experiment v2

[Open the v2 notebook](https://colab.research.google.com/github/Avistian/r0/blob/issue32-training-design/notebooks/training-v2.ipynb).
It selects `colab-verification-v2` by default. Start it yourself in a GPU runtime
and a fresh output directory; do not resume or overwrite the failed v1 packet.
The [approved v2 specification](specs/0032-training-v2.md) keeps the 3,000-update,
30-minute, 8-GiB limits, original seeds, architecture and all acceptance thresholds.
Only the optimizer schedule changes: LR stays at 0.001 for the first half of each
stage, then decays linearly to 0.0001 at the final update. The original
`colab-verification` mode remains constant-LR and separately selectable.

Each learning run saves `curve/step-00000000.json` and one point every 100 updates
through 800. Each point includes per-type losses and binary probabilities grouped
by the number of positive context labels. Initial/final per-query records remain
available. Measurement time consumes the same wall-time budget; intermediate
results never select a checkpoint or change the experiment. Only update 800 feeds
learning acceptance. A failure remains a failure and does not trigger a retry.

For local mechanics only, use `configs/training/cpu-smoke-v2.toml`. This runs the
bounded overfit/recovery/failure packet with cooldown and leaves learning acceptance
NOT_RUN. Successful CPU verification does not establish a successful v2 Colab result.
