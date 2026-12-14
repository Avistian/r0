# #367 · Opt-in 512-column generator

The [Step 0b census](../admission/README.md) recorded 384 refusals in
384 requests for 512 columns. The shared linear task controls rejected
the shape before family-specific admission. Request
`LinearRecipe(version="linear-production-v2")` to allow up to 60,000
rows and 512 features. Its version participates in random stream and
recipe identity. Existing recipes and the separate TabICL shape carrier
retain their original limits. No request is padded, narrowed or retried.

## Results

| Shape | Default / 48 | Production / 48 | Production groups / 5 |
| --- | ---: | ---: | ---: |
| [4,096 × 256](results/4096x256.csv) | 11 | 36 | 5 |
| [4,096 × 512](results/4096x512.csv) | 11 | 30 | 5 |
| [10,240 × 512](results/10240x512.csv) | 8 | 27 | 5 |
| [25,000 × 512](results/25000x512.csv) | 7 | 22 | 4 |
| [60,000 × 256](results/60000x256.csv) | 0 | 12 | 3 |
| [60,000 × 512](results/60000x512.csv) | 7 | 10 | 2 |

At 25,000 × 512 the production profile admitted **22 of 48** families.
Seven analytic, three causal, eight network and four tree families
completed. All 16 graph families refused, 14 at the aggregate graph
budget and two at the parameter preference draw limit. **D8 stays on
HOLD** pending admission from the fifth group. The tree group includes
fitted trees, preserving the [baseline grouping](../admission/results/summary.csv).

The paired CSVs report validation-inclusive table time in seconds,
wall time per attempt including imports, peak worker RSS in bytes and
verbatim errors. A `COMPLETED` cell means an exact, training-eligible
table. A blank table time means no completed table. Timeouts and RSS
stops stay separate from refusals. [Raw receipts](results/raw) include
array hashes and the exact task identity where available.

## CPU replay

Use the repository Python environment from the repository root on Linux.

```bash
set -eu
D=docs/verification/issue367/generator-width
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
OUT=$(mktemp -d)
(cd "$D/results" && sha256sum --quiet -c SHA256SUMS)
python "$D/report.py" "$D/results" "$OUT/recount"
diff -r "$D/results" "$OUT/recount"
python "$D/measure.py" "$OUT/workers"
python "$D/report.py" "$OUT/workers" "$OUT/fresh"
cat "$OUT/fresh/summary.csv"
```

[measure.py](measure.py) runs up to three isolated workers in parallel
through [bench_family_speed](../../../../scripts/bench_family_speed.py).
Each case requests one regression table, seed 173, 50% context, hashes
only, 120 seconds and 4 GiB RSS per worker. As in Step 0b, production
changes family controls as well as budgets. Both profiles use v2
above 256 features. The 256-column controls retain exactly the old
version choices. To isolate one request, omit `--wide-linear` for the
legacy baseline or include it as below.

```bash
python scripts/bench_family_speed.py --families analytic/linear \
  --limits production --sizes 60000x512 --seeds 1 --seed-start 173 \
  --wide-linear --hash-only --out "$OUT/linear.json"
```

The native upstream source and seven response functions do not use
these task controls. Their [separate measurements](../admission/README.md)
remain unchanged. These one-seed generator probes cannot establish
sustained throughput, a training mixture or learner quality. GPU
throughput and memory are **NOT MEASURED**.
