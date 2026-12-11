# All-family generation timing census

All 48 production catalog families completed at **1,024 rows × 64 features**, regression seed 173, one numerical thread. One observation per family; these are not medians across draws or production rate guarantees. Source `126f9849` remained unchanged; per-case raw reports and source/environment identity are retained here.

Generation includes full validation. Import/setup, hashing and archive writing are excluded from that column and retained separately in [times.csv](times.csv). Every array, recipe, source-task identity and archive-member hash matches the original retained 1,024-row census.

| Family | Generation + validation (s) | Archive bytes |
| --- | ---: | ---: |
| analytic/linear | 0.011 | 524,633 |
| analytic/grouped | 0.021 | 526,700 |
| analytic/polynomial | 0.026 | 525,170 |
| analytic/quadratic | 0.041 | 664,125 |
| analytic/rff | 0.094 | 1,203,815 |
| analytic/periodic | 0.018 | 527,155 |
| analytic/radial | 0.040 | 695,936 |
| analytic/sinusoidal | 0.208 | 685,016 |
| analytic/gp | 21.468 | 1,394,059 |
| analytic/composition | 2.378 | 2,602,726 |
| causal/forward | 0.052 | 486,030 |
| causal/layered | 0.045 | 507,005 |
| causal/redirection | 0.054 | 471,367 |
| graph/mixed | 2.045 | 2,351,224 |
| graph/mlp | 1.790 | 2,237,721 |
| graph/tree | 0.733 | 1,383,329 |
| graph/disc | 2.030 | 1,519,384 |
| graph/lin | 1.385 | 1,606,934 |
| graph/quad | 13.802 | 7,019,996 |
| graph/gp | 5.740 | 7,268,177 |
| graph/em | 1.366 | 1,218,869 |
| graph/prod | 10.669 | 5,517,408 |
| graph/attachment | 1.996 | 2,344,522 |
| graph/motif | 5.870 | 6,289,927 |
| network/mixed | 0.185 | 665,424 |
| network/dense | 0.098 | 568,951 |
| network/individual-sparse | 0.109 | 583,977 |
| network/block-sparse | 0.108 | 569,122 |
| network/skip | 0.127 | 573,342 |
| network/residual | 0.148 | 612,735 |
| network/irregular | 0.113 | 597,071 |
| network/gated | 0.186 | 665,210 |
| network/hyperprior | 0.240 | 659,369 |
| tree/hard | 0.078 | 529,569 |
| tree/soft | 0.065 | 527,073 |
| tree/hard-pruned | 0.092 | 529,574 |
| tree/soft-pruned | 0.061 | 527,084 |
| tree/ensemble | 0.171 | 566,175 |
| graph/parents-tabiclv2 | 2.187 | 2,121,584 |
| graph/parents-mitra2 | 3.794 | 3,761,600 |
| graph/parents-extension | 2.137 | 2,121,553 |
| graph/pipeline | 2.804 | 3,016,135 |
| graph/source-i2 | 2.895 | 2,818,709 |
| fitted-tree/dt | 0.633 | 1,286,670 |
| fitted-tree/extra_trees | 0.559 | 1,293,240 |
| fitted-tree/rf | 0.547 | 1,299,261 |
| fitted-tree/gbdt | 0.580 | 1,293,318 |
| tree/direct-forest | 0.414 | 811,196 |

31/48 observations are below one second. This does not establish a subsecond bound over seeds or maximum shapes. The requested 60K × 256 envelope and A100 supply/disk sizing need separate qualification.

Reproduce using the existing project environment, a fresh output file and the frozen checkout:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python scripts/bench_family_speed.py --all-families --rows 1024 --features 64 \
  --seeds 1 --seed-start 173 --limits production --timeout 120 --rss-mib 4096 \
  --out /tmp/family-census-fresh.json
```

The exact executed harness is retained in the parent directory. Actual RSS was supervised by Linux `/proc` polling at 50 ms; transient overshoot is possible. No other agent tests or generation ran during this census.
