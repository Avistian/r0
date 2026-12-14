# #367 G5 · bounded synthetic tree fits

The four `fitted-tree/` catalog families already fit **128 independent synthetic
training rows** each. The `mitra-fit128-v1` production profile preserves those
128 rows when the prediction population grows. Episode context and query
rows never enter fitting. Changing the split preserves the fit, features and
targets. There is no additional sampling from the episode.

The legacy contract caps fitting width at 256 and prediction rows at 20,000.
It serializes the prediction values and raw draws. The new
`mitra-fit128-request-r0-v1` accepts the original `mitra-fit128-plan-r0-v1` or
`mitra-fit128-plan-fp32-v1` and allows
up to 60,000 predictions at 512 features. It retains the training arrays,
draws, exported trees, backend settings, prediction stream snapshot and a
digest over the fit, row count and snapshot. Replay reconstructs the fresh
features from the shared feature laws and evaluates the retained trees.
The realized version is `mitra-fit128-realized-r0-v1`. The digest detects
accidental changes and requires a trusted external record for authenticity.

The caller's resource limits apply to the retained fit and prediction
workspace. Oversized, incompatible or over-budget requests refuse directly.
The profile preserves each requested family, including its backend settings.
The original production profile remains available.

## MEASURED original CPU results

[Eight isolated requests](measurements.jsonl) used regression, seed 173,
half context, production limits, Linux CPU and one thread per process.
Each produced exactly 512 features and the requested number of rows, passed
training eligibility and retained exactly 128 fitting rows. Within each
size all four input hashes agree. Seconds cover generation and validation.
Peak process RSS includes imports. Each entry is one observation.

| Family | 25,000 rows, s | Peak MiB | 60,000 rows, s | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| dt | 3.47 | 659 | 8.48 | 987 |
| rf | 5.12 | 653 | 7.90 | 985 |
| extra_trees | 5.27 | 653 | 8.96 | 985 |
| gbdt | 3.29 | 661 | 7.78 | 989 |

The 512-column measurements used a temporary source tree combining this
change on `02a18c80` with the Step 0b generator-width implementation of
`linear-production-v2`. The SHA-256 of that width branch's staged
`git diff --cached -- src` was
`1484a9175cb403a5636dd1fc1aed26508dd8cddaa13a386a558582e99187369c`.
A checkout without that dependency refuses 512-column task controls.
For widths up to 256, use `linear-v1` through 20,000 rows and
`linear-production-v1` above 20,000.

## MEASURED integration checks on main at `48200939` plus G5

The public family API binds `linear-fp32-v1` to the new FP32 fit plan.
This keeps the original plan replayable and uses FP32 draws, tree traversal
and numeric output for the new plan. Scikit-learn still uses internal
double precision during fitting. Classification targets remain integers.

[All 16 CPU checks](rebase-checks.jsonl) completed at the two largest
512-column shapes with four concurrent processes. Each original recipe,
input tensor and target tensor matched its retained SHA-256. The FP32
checks have separate identities and verify the input, score and target
dtypes for regression. Run the loop below once as shown and once with
`--fp32` appended to the check command.

## Reproduction

From the repository root with the width change present, run

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
for n in 25000 60000; do
  for family in dt rf extra_trees gbdt; do
    python docs/verification/issue367/trees/check.py "$family" "$n"
  done
done
```

[The CPU tests](../../../../tests/priors/test_mitra_compact.py) cover
small classification replay for all four families, changed split and
threshold checks, comparison to the legacy path, refusals and large-row
requests at eight features. These tests run without the width change.
The measurements establish admission at one seed. Sustained throughput,
learner quality and GPU memory remain unmeasured.

## MEASURED six-size admission after the rebase

The previous [G5 census](https://github.com/Avistian/r0/tree/54e92cd0dcdcc69278d2e8412a009a5669537b2f/docs/verification/issue367/trees/results)
included FP64 arrays. Its results cannot establish FP32 admission. This fresh
CPU census uses the current FP32 task profile under both limits. Production
requests select the compact profile for fitted trees and the bounded fan-in
profile elsewhere. Each column covers 48 families. Timeouts count separately
from refusals. The CSVs give each family's outcome, time, peak RSS and error.

| Rows × features | Default | Production | Production groups | Production refusals | Production timeouts |
| --- | ---: | ---: | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 21 | 40 | 5 | 8 | 0 |
| [4,096 × 512](results/4096x512.csv) | 11 | 37 | 5 | 11 | 0 |
| [10,240 × 512](results/10240x512.csv) | 8 | 34 | 5 | 14 | 0 |
| [25,000 × 512](results/25000x512.csv) | 7 | 31 | 5 | 16 | 1 |
| [60,000 × 256](results/60000x256.csv) | 17 | 31 | 5 | 17 | 0 |
| [60,000 × 512](results/60000x512.csv) | 7 | 26 | 5 | 21 | 1 |

Production admitted all four fitted-tree families at every size. At
25,000 × 512 it admitted 7 analytic, 3 causal, 4 graph, 9 network and
8 tree families. This clears the 20-family floor for this seed.
At both 25,000 × 512 and 60,000 × 512, analytic/composition timed out
under both limit settings. Every outcome is retained, without substitution.

The [raw observations](results/raw) reproduce the [summary](results/summary.csv)
and [checksums](results/SHA256SUMS) byte for byte. The replay checks FP32
for all reported floating arrays. Generation used seed 173, six concurrent
single-threaded workers, a 4 GiB RSS guard and 120 seconds per case.
Timing includes contention on a shared host. GPU performance and downstream
quality are **NOT MEASURED**.

Run the following from the project root using fresh output directories.
The first command measures. The second only replays the committed records.

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=""
R=docs/verification/issue367/trees
python "$R/census.py" /tmp/g5-cases /tmp/g5-report --workers 6
python "$R/census.py" "$R/results" /tmp/g5-replay
diff -qr "$R/results" /tmp/g5-replay
```
