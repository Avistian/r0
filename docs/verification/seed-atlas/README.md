# Generator seed atlas

A small, replayable picture of what the cheap `broad-v1` generators produce across fixed
seeds. `scripts/build_seed_atlas.py` generates every task and measures it;
`scripts/seed_atlas_report.py` aggregates, diffs and renders. Together they write:

| Output | Committed | Contents |
| --- | --- | --- |
| `docs/verification/seed-atlas/summary.json` | yes | Compact aggregates per family and task type: success counts, summary statistics and the mean class-balance vector. No per-seed records. |
| `docs/evidence/seed-atlas/v1/atlas.html` | no (gitignored) | One static page: request, counts, statistics, SVG histograms and scatter plots, failures and the base diff. |
| `docs/evidence/seed-atlas/v1/atlas.json` | no | Every per-seed record: selected recipe, status, error and metrics. |
| `docs/evidence/seed-atlas/v1/diff.json` | no | Mean and standard-deviation changes against a base summary. |

## Frozen request: `seed-atlas-v1`

- Profile `broad-v1`; families `linear`, `grouped`, `polynomial`, `quadratic`, `rff`,
  `periodic`, `radial`, `sinusoidal`.
- 50 seeds per family and task type: seed `100000 + i` and `task_id = i` for `i` in 0..49.
- Task controls (the `configs/generation/profile-polynomial-cpu.toml` shape), via
  `LinearRecipe(rows=128, context_rows=96, features=8, signal_features=8, active_features=4, ...)`:
  - regression: `noise_ratio=0.5`;
  - binary: `noise_ratio=0, task_type="binary", classes=2`, default `separation=1.0`
    (classification rejects observation noise).
- CPU only, `torch.set_num_threads(1)`, and a 120 s per-task timeout. A timeout is recorded
  as a failure; none was hit in the committed run.

Changing any of these requires a new atlas id; the script refuses a changed request under
`seed-atlas-v1`.

## Measurements

For each task: total rows and feature count from `inspect_task`; class balance as
`observed_counts / total_rows` for every declared class, including zeros (null for
regression); target variance as the squared `inspect_task` target standard deviation
(population variance over all rows); mean absolute off-diagonal Pearson correlation
between features; and mean absolute Pearson correlation of each feature with the target,
using the integer label for classification. Zero-variance columns are skipped.

Summary statistics are mean, standard deviation (ddof=1), minimum, quartiles and maximum
across successful seeds, rounded to six significant digits in the committed summary.
`stats_order` names their positions. A refused or failed task is recorded with its
stage and message and is never resampled.

Rows and features are fixed by the request, so the scatter plots use metrics that vary:
target variance against mean |feature–target correlation|, and, for classification,
majority class share against mean |feature correlation|.

## Running

```sh
python3 scripts/run_check.py python scripts/build_seed_atlas.py \
  --out docs/evidence/seed-atlas/v1 \
  --summary-out docs/verification/seed-atlas/summary.json \
  --base-ref origin/main
```

The full run takes about 15 seconds on a laptop CPU. The same checkout and environment
give a byte-identical summary. The summary records Python, NumPy and torch versions, so
an environment change is visible when numbers move.

`--base-ref REF` reads `docs/verification/seed-atlas/summary.json` from `REF`; if the
file does not exist there, the diff says `NO_BASE_SUMMARY` and the run still succeeds.
`--base-summary PATH` uses a local file instead. Diffs never fail the default run.
`--fail-on-diff` exits 1 when a compared mean moves by more than five standard errors of
the difference, `5 * sqrt(std_base^2 / n_base + std_new^2 / n_new)` over successful seeds.

`tests/generation/test_seed_atlas.py` runs the same functions on a tiny request;
the N=50 run is not part of `make check`.

## Not in v1

`gp` and `composition` are deferred. Exact GPs and 1–64-component compositions have
variable CPU cost, and their `broad-v1` settings could exceed the few-minute budget. They
need their own atlas id and timeout once their cost is measured.
