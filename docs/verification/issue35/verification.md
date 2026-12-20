# Checks on the architecture screen

The [screen](README.md) ran in a separate worktree based on
`1f1f175e225fe766ee373df303d7a6fc106f98df`. The accelerator revisions
and exact inputs are in the [attempt register](attempts.csv) and
[reproduction guide](reproduce.md). Changes after the last worker add
local analysis, tests and documentation. No later edit changes the
model, optimizer, worker or training input.

## What was verified

| Check | Evidence |
|---|---|
| Model behavior | [Tests](../../../tests/model/test_architecture35.py) cover all layouts, attention on both axes, tile boundaries, skipped query interactions, feature coordinates, QASSMax precision, gradient agreement, saving and loading. |
| Trained query isolation | The [24 trained checks](reproduce.md#6-check-a-trained-predictor-for-information-passing-between-queries) found bit-identical first outputs when the other 255 queries were zeroed. Removing the other queries changed the largest raw output by less than 0.000007 in absolute value. |
| Data and initialization | An independent cache rebuild matched byte for byte. The [preflight](preflight.txt) matched 64 views and 96 previous development errors. Every shared weight matched across layouts within each seed. The two training attempts have identical opening weights and identical starting spread. |
| Handoffs and guards | [Runner tests](../../../tests/model/test_search35.py) cover deterministic continuation, costs and qualification. [Stability tests](../../../tests/model/test_stability35.py) reject missing, mismatched and failed checks. Each of the 16 measured capacity cells ran on an A100 with both forward and backward Flash dispatch verified per layout. |
| Selection | The [private build](../../../scripts/architecture35/report.py) validated 384 sets of raw query predictions per checkpoint, 1,152 for the repaired comparison. Replay required exact split, query order and model identities. The excluded comparison also retained 1,152 local sets. No real-data uploads. |
| Anonymous results | [Replay tests](../../../tests/model/test_release35.py) check the decision, thresholds, filtered dataset order, charts, spread counts, recall, shared cache, starting identities, costs and labels. Independent arithmetic recovered the decisions. Adding the plot and minority diagnostics left the paired error and decision files byte-identical. |

The CPU machine ran Linux on ARM64, Python 3.12.3, PyTorch 2.15.0+cpu,
NumPy 2.5.5 and scikit-learn 1.9.1. The GPU [qualification](small/survey.json)
used PyTorch 2.15.0+cu132. The [cost record](costs.md) describes the
incomplete first C2 opening inference process and the clean replay.

## Offline browser check

I [generated the interactive report](README.md#explore-the-two-seeds-in-a-browser)
twice using fresh output paths. The two pages were byte-identical.
Running the generator on a changed input refused the build, and reusing an
output path preserved the original file. In headless Chromium I switched
among three challengers and all four task filter settings. I selected
all 288 displayed dataset points across those settings, checked their
seed means, and verified the extremes, total Skill changes and displayed
scores against the public evidence. Each of five viewport widths from
320 to 1,280 pixels showed all five plots with no overflow of the page.
The larger illustrations can scroll inside their containers on phones.
The browser observed no uncaught exceptions or external requests.

## Replay without the private run tree

I exported the tracked source, scripts, model tests, project metadata,
development descriptors and #35 evidence from `d9e09183` into a fresh
directory. I removed the experiment directory variables and verified
that Python imported the modules from the export. There were no
checkpoints, raw data, private output folders or Git metadata inside it.
The public replay reproduced the ranking and the independent selection
tests. All 104 focused tests passed in that export with network sockets
disabled. Building the browser page with `python -I -S` reproduced the
local HTML byte for byte.

## Repository verification

| Command | Result |
|---|---|
| `python3 scripts/run_check.py pytest tests/model/test_*35.py` | 104 passed |
| `make check` | 6669 passed, 1 skipped, 6 deselected |
| `make smoke` | PASS at 100 steps |
| `make eval-smoke` | Returned all six expected rows |
| `make test-all TEST_JOBS=6` | 11,766 passed, 1 skipped, 11,767 executed exactly once |
| `python -m architecture35.report verify docs/verification/issue35/small` | Reproduced all three checkpoint scores. No eligible challenger. Retain B, A and C1. |

Use the [environment and Python path](reproduce.md) for the public replay.
The [linear generator test](../../../tests/priors/test_linear_generation.py#L64)
`test_device_is_explicit_and_gpu_agrees_with_cpu[cuda]` was skipped because
this host has CPU-only PyTorch. The A100 runs verified operator dispatch and
the CPU checks verified the same learning conclusions. They do not
substitute for the skipped CUDA unit test.

A first repeat of the exhaustive suite accidentally discovered temporary
pytest fixtures saved under the worktree by an earlier full run. I moved
those test artifacts outside the checkout. The next local processes
stopped without final summaries. I discarded both incomplete results,
restarted with fresh output directories and checked the final logs
and exactly-once shard receipts. No project tests were removed.
The [hourly billing extract](posted.json) was refreshed while the
suites ran. I reran all 104 focused tests with the completed hours.

## Smoke evidence

The repository smoke commands exercise the project's tiny integration
configuration. Use the [paired error analysis](analysis.md) for the
trained transformers.

| Smoke loss | Before | After |
|---|---:|---:|
| Regression | 0.20489564 | 0.00779308 |
| Binary | 1.01196468 | 0.00004971 |
| Multiclass | 1.79978967 | 0.00007844 |

| Evaluation task | Metric | Value | Record SHA-256 |
|---|---|---:|---|
| regression | rmse | 1.6096635 | `ac14d3193ac045025046a6e49b8a17ed2e267a6af74726aec4c56d6007547306` |
| regression | mae | 1.2452175 | `ac14d3193ac045025046a6e49b8a17ed2e267a6af74726aec4c56d6007547306` |
| binary | brier | 0.49116711 | `d445c8d1de888e5e81cffcaf4021b036e9d4b8b15e2a245de86947a0b70fbaa7` |
| binary | accuracy | 0.75 | `d445c8d1de888e5e81cffcaf4021b036e9d4b8b15e2a245de86947a0b70fbaa7` |
| multiclass | brier | 1.9523922 | `30378690abc8fb9ab2e0eaa8e9c0cbf5e726bb4b3291a98bb6ab63cdc6842e79` |
| multiclass | accuracy | 0 | `30378690abc8fb9ab2e0eaa8e9c0cbf5e726bb4b3291a98bb6ab63cdc6842e79` |
