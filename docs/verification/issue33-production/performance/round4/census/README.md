# All-family timing after the fourth round

All 48 production catalog families completed at **1,024 rows × 64 features**, regression seed 173, one numerical thread. One observation per family, not a multi-seed bound. Source `6fc38d0d` stayed unchanged. Every array, recipe, task identity and archive member matches the [previous census](../../round3/census/README.md). Integrated runtime at `555fe9ea` has the same Python source-tree fingerprint.

31/48 observed generation times are below one second. This does not qualify 60K × 256 shapes, A100 throughput or a production reservoir. Imports, hashing and archive writing are excluded from generation time and retained separately in [CSV](times.csv).

| Family | Generation + validation (s) | Archive bytes |
| --- | ---: | ---: |
| analytic/linear | 0.011 | 524,633 |
| analytic/grouped | 0.019 | 526,700 |
| analytic/polynomial | 0.018 | 525,170 |
| analytic/quadratic | 0.042 | 664,125 |
| analytic/rff | 0.086 | 1,203,815 |
| analytic/periodic | 0.017 | 527,155 |
| analytic/radial | 0.035 | 695,936 |
| analytic/sinusoidal | 0.198 | 685,016 |
| analytic/gp | 20.910 | 1,394,059 |
| analytic/composition | 2.249 | 2,602,726 |
| causal/forward | 0.047 | 486,030 |
| causal/layered | 0.038 | 507,005 |
| causal/redirection | 0.047 | 471,367 |
| graph/mixed | 1.957 | 2,351,224 |
| graph/mlp | 1.557 | 2,237,721 |
| graph/tree | 0.663 | 1,383,329 |
| graph/disc | 1.814 | 1,519,384 |
| graph/lin | 1.342 | 1,606,934 |
| graph/quad | 13.055 | 7,019,996 |
| graph/gp | 5.370 | 7,268,177 |
| graph/em | 1.294 | 1,218,869 |
| graph/prod | 9.792 | 5,517,408 |
| graph/attachment | 2.027 | 2,344,522 |
| graph/motif | 5.717 | 6,289,927 |
| network/mixed | 0.174 | 665,424 |
| network/dense | 0.083 | 568,951 |
| network/individual-sparse | 0.142 | 583,977 |
| network/block-sparse | 0.094 | 569,122 |
| network/skip | 0.094 | 573,342 |
| network/residual | 0.122 | 612,735 |
| network/irregular | 0.112 | 597,071 |
| network/gated | 0.153 | 665,210 |
| network/hyperprior | 0.197 | 659,369 |
| tree/hard | 0.072 | 529,569 |
| tree/soft | 0.066 | 527,073 |
| tree/hard-pruned | 0.063 | 529,574 |
| tree/soft-pruned | 0.060 | 527,084 |
| tree/ensemble | 0.121 | 566,175 |
| graph/parents-tabiclv2 | 2.017 | 2,121,584 |
| graph/parents-mitra2 | 3.526 | 3,761,600 |
| graph/parents-extension | 2.066 | 2,121,553 |
| graph/pipeline | 2.723 | 3,016,135 |
| graph/source-i2 | 2.666 | 2,818,709 |
| fitted-tree/dt | 0.459 | 1,286,670 |
| fitted-tree/extra_trees | 0.534 | 1,293,240 |
| fitted-tree/rf | 0.515 | 1,299,261 |
| fitted-tree/gbdt | 0.508 | 1,293,318 |
| tree/direct-forest | 0.391 | 811,196 |

Reproduce using the existing project environment and a fresh output file on the frozen runtime:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/bench_family_speed.py --all-families --rows 1024 --features 64 \
  --seeds 1 --seed-start 173 --limits production --timeout 120 --rss-mib 4096 \
  --out /tmp/round4-family-census-fresh.json
```

The exact executed harness is retained in the parent directory. Actual RSS was supervised by Linux `/proc` polling at 50 ms; transient overshoot is possible. Other agent tests/generation were paused. See common.json and per-family raw records for the source/environment identities.
