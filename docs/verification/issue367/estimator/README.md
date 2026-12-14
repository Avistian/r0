# #367 G1 · graph working memory

The opt-in production profile `calibrated-graph-v1` separates the
workspace needed to fit independent calibration rows from the workspace
needed to evaluate the resulting graph. Production still allows 8 GiB
of estimated working memory and 8 million parameters. Every failed draw
remains visible.

## Measurement

[Four Linux CPU worker receipts](graph-lin.json) compare `graph/lin`
at seed 173 with a 50% context share, a 4 GiB process RSS stop and a
120-second deadline. Width 256 isolates admission from the separate
task-width change. The historical profile is the control.

| Rows | Profile | Planned graph bytes | Peak process RSS bytes | Generation + validation seconds |
| ---: | --- | ---: | ---: | ---: |
| 25,000 | original | 8,437,634,556 | 806,268,928 | 6.34 |
| 25,000 | calibrated-graph-v1 | 2,042,434,556 | 811,974,656 | 8.02 |
| 60,000 | original | refused before receipt | 401,473,536 | — |
| 60,000 | calibrated-graph-v1 | 4,582,594,556 | 1,305,403,392 | 11.57 |

At 25,000 rows both estimates covered the measured peak. The old plan
charged more than ten times that peak. Both runs planned 702,376
parameters and returned matching hashes for inputs, scores, targets and
split indices. Changing the version changes recipe identity. At 60,000
rows the new plan remained above the measured peak and admitted the
requested dimensions. The old refusal and its exact message are retained.

The resource model uses the measured discrepancy to identify where
planning charged the wrong row count. The coefficients come from the
existing runtime allocation model. No ratio from this one seed is applied
to other families. Times reflect a shared CPU host. These observations
cannot establish throughput or a worst-case memory bound.

## How admission works

The [planner](../../../../src/r0/modules/priors/lib/joint_graph_admission.py)
keeps the existing storage for retained parameters, calibration records,
analysis and replay. It adds the larger of two sequential peaks.

- **Fit** uses the original receiver and prefix workspace formula with
  the calibration row count and its existing 256-row floor. This catalog
  uses 64 calibration rows. Fitting finishes before emission.
- **Emission** uses the [float64 runtime accounting](../../../../src/r0/modules/priors/lib/graph_workspace.py)
  at the largest of the task rows, calibration rows and 256. It reserves
  graph state, the widest parent or root input, output and feature
  buffers, the largest planned function workspace, root workspace and
  the largest pipeline workspace.

Parameter checks, remaining raw-ledger allocation and the subsequent
frozen graph admission checks still apply. The plan estimates joint graph
memory. Process RSS also includes imports, allocation overhead and
other stages. Retain the external RSS stop.

The profile changes only the 11 plain, attachment and motif geometry
families. It leaves parent composition, sampled pipelines, I2 and all
non-graph mechanisms unchanged. The saved identities are
`geometry-graph-calibrated-v1`, `joint-graph-request-v2` and
`joint-graph-admission-v2`. Replay recomputes the plan and rejects
altered admission records. Previous versions retain the historical
formula and the production default stays `original`.

## Repeat locally

From the repository root with its existing environment, run

```bash
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
out=$(mktemp -d)
for profile in original calibrated-graph-v1
do
  python scripts/bench_family_speed.py --families graph/lin \
    --seeds 1 --sizes 25000x256,60000x256 --limits production \
    --production-profile "$profile" --hash-only --out "$out/$profile.json"
done
```

The retained file concatenates the two `cases` arrays. Compare statuses,
shapes, planned bytes and array hashes. RSS and elapsed seconds vary.
The same profile can be selected in `scripts/configure_production_run.py`.

## Combined six-size census with the proposed wider task

These measurements include the [width change at 3e485024](https://github.com/Avistian/r0/pull/400)
and the calibrated production profile together. The width change is a
separate review. Applying this estimator to the older 256-feature task
alone does not enable 512 features.

| Shape | Default / 48 | Production / 48 | Production groups / 5 |
| --- | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 11 | 36 | 5 |
| [4,096 × 512](results/4096x512.csv) | 11 | 32 | 5 |
| [10,240 × 512](results/10240x512.csv) | 8 | 28 | 5 |
| [25,000 × 512](results/25000x512.csv) | 6 | 24 | 5 |
| [60,000 × 256](results/60000x256.csv) | 0 | 15 | 4 |
| [60,000 × 512](results/60000x512.csv) | 7 | 11 | 3 |

The **D8 admission floor is met in this combined single-seed run**.
At 25,000 × 512 the 24 successful production requests span six analytic,
three causal, three graph, eight network and four tree families.
Graph linear, MLP and tree passed. There were 22 explicit refusals
and two timeouts (analytic composition and graph GP). At 60,000 × 512
only graph linear joined the seven analytic and three causal successes.
The 36 refusals and one timeout at this size remain visible. CPU
contention affects timing. The 25,000-row composition case passed in
the previous run and timed out here even in the unchanged default
profile. No timeout was replaced with a previous success.

[Raw receipts](results/raw) and [totals](results/summary.csv) preserve
all 576 calls. The width census scripts generated the tables on Linux
using two isolated workers at once. In a checkout containing both
changes, use the same commands as the width report, adding
`production_profile="calibrated-graph-v1"` to the case dictionary
only when `limits == "production"` in `measure.py`. Use the same
case definition for the report. Equivalently, request
`--wide-linear --limits production --production-profile calibrated-graph-v1`
in the benchmark and use `--wide-linear --limits default` for the
control. Use seed 173, one draw, hashes only, the default 120-second
deadline and 4 GiB RSS guard. The worker's exact time and RSS can vary.
This result cannot establish an all-family pass, a learner score, a
GPU memory bound or a rate of supply.
