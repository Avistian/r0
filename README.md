# r0

A small tabular foundation model (TabPFN-style), pretrained on synthetic data, built by a
personal software factory. Research code: no guarantees, not for production.

## Usage

Requires Python 3.12 and uv. From the repository root:

```sh
make setup && make check
uv run r0 --version
```

`uv run` runs `r0 --version` in the project's virtual environment.

## Explorer tutorial

Use the local explorer to generate synthetic datasets, understand their mechanisms,
and save examples you can reopen. Start with this small CPU walkthrough.

### 1. Start the explorer

After the one-time `make setup` above, run from the repository root:

```sh
python3 scripts/run_check.py python scripts/explore.py --out outputs/explorer --port 8765
```

Open <http://127.0.0.1:8765/> in your browser. Keep the terminal running; press
Ctrl+C to stop the server. Datasets remain in `outputs/explorer`. Restart with the
same `--out` directory to reopen them. If the port is occupied, choose another
`--port` and use that port in the URL.

### 2. Generate your first dataset

1. In **Generator**, select **Linear**.
2. Set **Total rows** to **32**, **Features** to **2**, and **Prediction task** to
   **Regression**. Keep the default CPU device and resource limits.
3. Click **Generate dataset** and wait for **Ready**. Generation saves the dataset
   automatically. The cards show its rows, features, context rows and query rows.
4. Open **Adjust generation settings** to inspect the seed, task identifier,
   context size, active features and noise level. **Next task** advances to another
   task; fitted and frozen presets explain which mechanisms they retain.

Context rows provide the labeled examples; query rows are the prediction targets.
The explorer can show their synthetic ground truth for diagnosis.

### 3. Understand what was generated

In **Dataset**, choose a feature and inspect its distribution, target distribution,
and scatter plots. Enter an original row index next to **Inspect row**, then click
**Show row**. Charts may sample rows; the download contains the full dataset.

Try these other paths from **Generator**, clicking **Generate dataset** each time:

| Choose | Explore |
| --- | --- |
| **Explicit causal graph** or **Standalone network: dense** | Open **How it works**, click **Build generation graph**, and select a step to inspect its inputs, output and equation. |
| **direct forest** | Under **How it works**, expand **Matched component responses and split crossings**, click **List bound tree components**, then **Evaluate exact response points**. The plot includes split-boundary probes. |
| A preset under **Observations and missingness** | Under **How it works**, click **Inspect observations** to inspect final values, feature types, masks and retained transformation stages. |

Some presets fix their feature geometry or target type, so those controls become
read-only. Their notes describe available settings. **Advanced mechanism settings**
exposes the detailed construction controls when you need them.

![A generated causal dataset in the explorer](docs/integration/tickets-28-29-30-126/causal-browser.png)

### 4. Compare a controlled change

Return to **Linear** and generate a regression dataset. Open **Edit & compare**,
find **Compare two versions of this dataset**, select **Noise / signal**, enter
**0.5**, and click **Generate and save comparison**. Inspect the paired plots and
use **Download both datasets** to export the pair. This comparison keeps the seed,
shared input columns and context/query split fixed.

Causal mechanism edits and interventions have their own controls and semantics;
follow the selected family's notes. Unavailable controls disclose unsupported
combinations.

### 5. Download, reopen and replay

- **Download dataset** exports a ZIP; **Recipe JSON** exports the retained generation
  record. Charts also offer PNG/SVG downloads where supported.
- To reopen the saved data, expand **Identity, saved location and run measurements**
  and retain its archive path and task identifier. In **Replay or open saved data**,
  enter them and click **Open saved dataset**. These fields are filled for the current
  dataset. Archive paths must point inside the server's `--out` directory.
- To regenerate from its record, paste the exported recipe JSON into **Paste exported
  recipe.json** and click **Replay recipe**. Reopening reads the saved dataset;
  replay reconstructs it from its recorded recipe and random state.

If a request exceeds a time, memory or output limit, read the status message and
try a smaller dataset or a simpler preset. Increase limits deliberately in
**Recipe and run limits** or **Inspection resource limits**.

For notebook use, see [generation.ipynb](notebooks/generation.ipynb). The local
workflows above were browser-verified; hosted Colab validation remains separate.

## Verification environments

`make setup` explicitly syncs this checkout's `.venv` and activates its commit hook.
Verification commands (`make check`, its component targets and the commit hook) use
`scripts/run_check.py`. They require an existing environment, run uv in offline, no-sync mode, and select this checkout's `src` directory. Verification never
creates an environment or repairs missing dependencies; run setup explicitly when needed.

To deliberately reuse an existing environment without changing its editable installation:

```sh
make hooks
UV_PROJECT_ENVIRONMENT=/absolute/path/to/existing/.venv make check
```

The wrapper checks path files, editable finders and direct-URL metadata before and after
each command. A change fails verification and names the affected files; it is not silently
rolled back. This detects editable-install changes, not arbitrary writes by tested code.
An inherited active environment alone does not select reuse. The default remains `.venv`.
For other read-only verification commands, use `python3 scripts/run_check.py COMMAND ...`;
a bare `uv run` can sync an environment and is outside this guard.

`make preflight` checks source resolution and local hook activation. `make tokens` and the
commit hook run the same token checker over **all Git index blobs**, including JSON and
filenames containing spaces. Staged oversized content remains a failure even if its working
copy is replaced or deleted. The existing binary, lockfile and workflow exclusions remain.
Stage edits before checking the intended commit. Both paths also enforce the 1 MiB index
artifact limit. CI runs static checks and the exhaustive suite after explicit frozen
environment setup.

### Fast defaults and exhaustive tests

`make test` runs the explicit fast selection in `tests/fast-suite.txt`; `make check`
runs static checks followed by that selection. The target is under five minutes on
the development machine. This is a representative regression suite, not evidence
that the exhaustive generator combinations all passed.

```sh
make test          # fast regression suite
make check         # static checks + fast suite
make test-all      # every test, balanced parallel shards
make check-all     # static checks + every test
make test-serial   # every test, one pytest process
```

The fast selection includes every CLI, comparison, diagnostics, episode, featurizer,
oracle, replay and workflow test; inexpensive generator/prior test files; and real
worker completion/timeout plus explorer inspection checks. Selection was informed by
retained CI timings, then measured locally. Expensive family cross-products,
calibrated population workflows and extended archive/replay matrices remain in the
exhaustive suite. No existing test, assertion or parametrization is removed.

Add a test file or node ID to `tests/fast-suite.txt` when it belongs in the fast
regression set, and remeasure the complete command. New files outside the selected
directories still run in exhaustive CI. `pytest` without the argument file also
remains exhaustive. See [shard commands and receipts](docs/ci-test-shards.md) for
`TEST_JOBS`, logs and full-suite verification.

## Tiny learner and Colab inspection

Inspect the TabICLv2-derived reference in the [notebook](notebooks/learner.ipynb)
or follow the [local guide](docs/learn/0031-forward-pass.md). See the
[accepted contract](docs/specs/0031-learner.md) for task heads, limits and adaptations.
These are fixed-parameter forward examples; #32 owns training and recovery.

## Predictive reference walkthrough

Issue #22 provides bounded CPU beta–Bernoulli, Dirichlet–categorical and linear/RBF GP
references. See [the worked reference cards](tests/fixtures/oracles/README.md) for
independent calculations, metric conventions and replay instructions. The
[accepted specification](docs/specs/0022-oracles.md) defines the scope.

```sh
python3 scripts/run_check.py python scripts/oracle_walkthrough.py --out /tmp/r0-oracle-evidence
```

## Generate and save datasets without the explorer

For a persistent Colab campaign, use the
[generation notebook](notebooks/generation-campaign.ipynb) and
[practical guide](docs/generation-campaign-guide.md). They cover a bounded
multi-family pilot, Drive persistence, interruption recovery, verified outcome
reports and a separate 100M planning example. Hosted Colab/reset validation remains
NOT_RUN; the guide distinguishes it from local resume evidence.

Run a bounded CPU generation job using an existing recipe:

```sh
python3 scripts/run_check.py r0 generate --config configs/generation/polynomial-cpu.toml --out /tmp/r0-datasets
```

The command prints a JSON completion summary. It saves dataset ZIP groups and
receipts under the output directory; repeat the same command to resume without
regenerating completed tasks. A timeout or incomplete run exits nonzero and keeps
completed groups. `--quiet` suppresses the summary but preserves errors. The
configuration sets task count, seed, shape, wall-time and storage limits. Other
examples live in `configs/generation/`. A `.json` config can instead contain the
public serialized `RunRequest`, including retained structural generator recipes.
Decoding and replay execute inside the timeout-protected worker.

Reload the saved tasks through the public API:

```python
from pathlib import Path
from r0.modules.generation import load_group

for archive in sorted(Path("/tmp/r0-datasets").glob("groups/**/*.zip")):
    for task in load_group(archive):
        print(task.inputs.shape, task.targets.shape)
```

## Training generator kernels

See [bounded batch consumption](docs/bounded-batch-consumption.md) for a runnable
example that feeds generated or saved episodes into an optimizer through the
shared episode interface.

See [direct GP kernel recipes](docs/gp-kernels.md) for RBF, Matérn, rational-quadratic
and spectral-mixture configuration, numerical limits and saved-task walkthroughs.

## Validation plan: checking the priors and the model

How to tell whether the synthetic prior is good and, once a learner exists, whether a model
trained on it is good. This is a design. Nothing in it has been run, and no number in it is
a measured result. Each experiment (V0–V19) has a question, a setup, a metric, a pass/fail
rule, a cost and its dependencies; the full cards are in
[the validation plan](docs/validation-plan.md),
[V0–V9 (priors)](docs/validation-priors.md) and
[V10–V19 (learner and model)](docs/validation-model.md). A threshold marked **†** is a
starting guess that the owner sets and freezes before the first run.

Rules for every experiment:

- Verdicts are `PASS`, `FAIL`, `INCONCLUSIVE` (the interval crosses the margin), `INVALID`
  (a control failed) or `NOT_MEASURED`. A missing check is `UNVERIFIED`, never a pass.
- Seeds, task lists, learners and margins are frozen and hashed first. Confirmation uses
  fresh seeds. A changed margin is a new protocol version. No rerolling and no dropping
  failed tasks; bootstrap over whole tasks and datasets, never over rows.
- Real tables are used to measure and compare, never to pick generator settings
  ([ADR 0002](docs/adr/0002-train-only-on-synthetic-relational-priors.md)). TabPFN is a
  yardstick only ([AGENTS.md](AGENTS.md)); its prior code is not open source, so it is
  compared through predictions.
- Experiments marked CPU run locally. Paid Modal runs start only through the guarded lane in
  [ADR 0004](docs/adr/0004-guarded-agent-compute-lane.md), after the owner approves the budget.

### Stages

Do not start a stage until the one before it is `PASS`, or the owner records why a `FAIL`
or `INCONCLUSIVE` is accepted.

| Stage | Experiments | Learner needed | Runs on |
| --- | --- | --- | --- |
| 0. Freeze | V0 | no | review |
| 1. Generator correctness | V1–V3 | no | CPU |
| 2. Task quality | V4–V8 | no | CPU |
| 3. Prior pilot | V9 | external harness | Modal |
| 4. Learner correctness | V10–V11 | yes, tiny | CPU or small GPU |
| 5. Training behaviour | V12–V15 | yes | Modal |
| 6. Decisive comparisons | V16–V19 | yes | Modal and CPU |

### Experiments

| ID | Question | Pass/fail rule (starting guesses marked †) | Cost |
| --- | --- | --- | --- |
| V0 | What do pass and fail mean? | Threshold register filled and hashed | none |
| V1 | Does each scalar and noise law follow its stated distribution? | KS or chi-square p ≥ 0.001† at 20,000 draws on 3 seed sets; a law shifted by 5%† must be rejected | CPU |
| V2 | Does every enabled profile have an independent witness, and do saved, replayed and online tasks agree? | Every profile `implemented-verified`; no mismatch or leaked query label | CPU |
| V3 | What does each profile produce, and did this change alter it? | 50† seeds per profile; "no change" PRs give identical hashes | CPU |
| V4 | Can the probes tell easy, nonlinear and noise tasks apart? | Easy and nonlinear gains have lower bound > 0.02†; noise gains have upper bound ≤ 0.02†; otherwise `INVALID` | CPU |
| V5 | Are tasks learnable but not trivial? | Per cell: excess over easy controls with lower bound > 0.02†; no nontrivial cell means `NEEDS_WORK` | CPU |
| V6 | Do real tables fall inside the prior's range? | ≥ 90%† of real tables covered per task type; ≥ 95%† inside each meta-feature range | CPU |
| V7 | Are tasks different from each other and the mix as requested? | 0 exact duplicates; near-duplicates ≤ 1%†; effective clusters ≥ 50%† of k; share error ≤ 0.02† | CPU |
| V8 | Does the open TabICL prior reach tables that r0's prior misses? | ≥ 90%† of TabICL tasks covered by r0 | CPU |
| V9 | Which prior choices help at small scale (arms A0–A6)? | Arm gain > 2× A0 seed-to-seed gap and on ≥ 2/3 of tasks | Modal, $20–39 |
| V10 | Does the model match exact answers (GP posterior, beta–Bernoulli, Dirichlet–categorical)? | Mean gap ≤ 0.02† nats; broken-mask control must fail the check | CPU, under $1 |
| V11 | Does it ignore row and feature order and follow the right things? | Exact invariances within 1e-4†; approximate ones p95 change ≤ 0.02†; the four public challenges pass | CPU |
| V12 | Is it learning the prior, family by family? | Held-out loss falls and flattens; seen–unseen gap < 5%†; no slice above the constant predictor | in every run |
| V13 | How big is the difference between seeds? | No pass/fail; the result sets the noise floor | 5 runs, unknown |
| V14 | Does loss keep falling with more tables and compute? | Each doubling beats the noise floor; last doubling ≥ 1%† | about 5.6× the largest run |
| V15 | Is it calibrated on the prior itself? | ECE ≤ 0.02†; interval coverage within 0.03† of nominal | in every run |
| V16 | Does prior B train a better model than prior A? | ≥ 5† paired seeds; lower bound of the gain above the frozen margin (1%† relative loss) | unknown, see card |
| V17 | Does a prior's model do well on the other priors' tasks and real tables? | Credit only if both hold; noise-level loss earns none | unknown, see card |
| V18 | How does r0 compare with baselines and TabPFN v2 on real tables? | Strictly beat class frequency or the mean; gap to TabPFN reported with no threshold | CPU, unknown |
| V19 | Are real-data probabilities and intervals trustworthy? | ECE ≤ 0.01† above the best of TabPFN v2 and logistic regression | with V18 |

Costs come from the project's prior build spec and research notes, which live outside this
repo (R0 sanity stage under $1, R1-size runs $5–40, the A0–A6 pilot $20–39). The figures
for V13, V14, V16 and V17 multiply those ranges and are estimates; the Modal timing smoke test
replaces them with measurements. Checks V1–V8 cost no cloud money.

### Planned tooling

The experiments reuse existing code (the [oracle cards](tests/fixtures/oracles/README.md),
[generator diagnostics](docs/specs/0023-generator-diagnostics.md),
[`scripts/report_diversity.py`](scripts/report_diversity.py),
[independent challenges](docs/specs/0024-challenges.md),
the [offline comparison runner](docs/specs/0026-offline-comparison.md) and the
[evaluation protocol](docs/specs/0025-evaluation-protocol.md)). Planned, not yet on `main`:
law contracts under `docs/contracts/laws/`, checked-in summaries under `docs/verification/`
with a PR template, a seed atlas (`scripts/build_seed_atlas.py`), the usefulness-gate design
(`docs/generator-usefulness-final-check.md`, on branch `docs/generator-usefulness-gate`),
and the model, training and evaluation code.

## Data attributions
The planned benchmark suite uses RelBench databases, each under its own terms:
rel-f1 (CC BY-NC-SA 3.0), rel-stack (CC BY-SA 4.0), rel-trial (ClinicalTrials.gov terms).
No data is stored in this repo.

## Licence
Apache-2.0 (see LICENSE).

## Local execution evidence

Keep generated logs, receipts, screenshots and run outputs under `docs/evidence/`,
which is ignored by Git. PRs should include concise results and reproduction
commands. Authored fixtures required by tests and walkthroughs remain versioned
under `tests/fixtures/`; they are inputs, not generated run outputs. Compact committed
summaries a reviewer can open live in [docs/verification/](docs/verification/README.md).

Historical issue #28 artifacts formerly under `docs/research/` are retained locally
in ignored `docs/evidence/issue-28/legacy-research/`. See the
[evidence retention note](docs/issue-28-evidence-retention.md) for the migration.

For a spatial causal graph and matching classification view, see the
[runnable spatial examples](docs/issue-28-spatial-functions.md).
A [high-frequency sinusoidal example](docs/issue-28-atomic-delivery.md#high-frequency-sinusoidal-mechanism)
also generates saved datasets directly from a JSON request.

## Paired regression and classification targets

`generate_dual_targets` generates one table and exposes its original continuous
labels alongside threshold-based class labels. Thresholds are explicit: equality
goes to the upper class, and empty classes are allowed. No query-dependent fitting
or balancing is performed. This is the named r0 reconstruction for the dual-target
requirement; the peer algorithm's exact mapping is undisclosed.

```python
from pathlib import Path
from r0.modules.priors import LinearRecipe, generate_dual_targets
from r0.modules.generation import save_group

pair = generate_dual_targets(
    LinearRecipe(rows=128, context_rows=96),
    boundaries=(-1.0, 0.0, 1.0),
    seed=28,
    task_id=0,
)
save_group(Path("/tmp/regression.zip"), [(0, pair.regression)], max_bytes=10_000_000)
save_group(Path("/tmp/classification.zip"), [(0, pair.classification)], max_bytes=10_000_000)
```

For classification archives directly from the CLI, use
`configs/generation/dual-target-cpu.toml` with `r0 generate`. The recipe retains the
original regression generator, so both views remain reproducible from the same seed
and task ID. Any supported regression generator can supply the underlying table.

[Task delivery comparison](docs/task-delivery.md).

[Watch training progress](docs/issue34-progress.md)
