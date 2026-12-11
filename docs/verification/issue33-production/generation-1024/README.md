# All-family 1024 × 64 CPU census

2026-12-11. All 48 families completed one regression draw each at seed 173 under
`bounded-production-candidate-v2`. Full generation validation and archive writes
were enabled. One numerical thread, sequential isolated workers, 60-second timeout
per subprocess including imports, 4 GiB RSS cap. No refusals, timeouts or RSS exits.

This is finite evidence for those exact draws, not all-seed or boundary qualification.
The production catalog narrows declared network/I2 sampling ranges; it is not an
unmodified research distribution. Times are single observations, not median/p95
estimates. Hardware is the local shared ARM64 WSL host, not an A100 producer host.
Archive time includes archive-member hashing. Peak RSS includes imported runtime.

This census precedes the final I2-only scope follow-up; retained module hashes
identify the measured code. Later I2 results, if present, must be read separately.

| Family | Generation + validation, s | Archive stage, s | Archive MB | Peak RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| analytic/linear | 0.0090 | 0.0456 | 0.525 | 390.6 |
| analytic/grouped | 0.0159 | 0.0524 | 0.527 | 391.4 |
| analytic/polynomial | 0.0295 | 0.0633 | 0.525 | 394.4 |
| analytic/quadratic | 0.0395 | 0.0762 | 0.664 | 400.7 |
| analytic/rff | 0.1020 | 0.1429 | 1.204 | 406.8 |
| analytic/periodic | 0.0144 | 0.0493 | 0.527 | 394.4 |
| analytic/radial | 0.0521 | 0.0762 | 0.696 | 400.0 |
| analytic/sinusoidal | 0.1807 | 0.1074 | 0.685 | 447.2 |
| analytic/gp | 21.5343 | 0.1394 | 1.394 | 724.0 |
| analytic/composition | 2.1058 | 0.5425 | 2.603 | 507.9 |
| causal/forward | 0.0450 | 0.0557 | 0.486 | 394.9 |
| causal/layered | 0.0374 | 0.0598 | 0.507 | 395.0 |
| causal/redirection | 0.0577 | 0.0810 | 0.471 | 395.4 |
| graph/mixed | 6.7251 | 0.3369 | 2.351 | 556.0 |
| graph/mlp | 4.2776 | 0.3253 | 2.238 | 433.0 |
| graph/tree | 0.7069 | 0.1931 | 1.383 | 417.2 |
| graph/disc | 3.9012 | 0.2497 | 1.519 | 515.9 |
| graph/lin | 4.5749 | 0.2238 | 1.607 | 414.2 |
| graph/quad | 31.4919 | 1.1542 | 7.020 | 528.7 |
| graph/gp | 5.4711 | 1.0271 | 7.268 | 521.6 |
| graph/em | 1.9393 | 0.1708 | 1.219 | 495.1 |
| graph/prod | 15.4825 | 0.8298 | 5.517 | 503.4 |
| graph/attachment | 8.1079 | 0.3666 | 2.345 | 465.4 |
| graph/motif | 10.6974 | 0.9526 | 6.290 | 547.0 |
| network/mixed | 0.2316 | 0.0733 | 0.665 | 403.8 |
| network/dense | 0.1495 | 0.0865 | 0.569 | 403.3 |
| network/individual-sparse | 0.1391 | 0.0658 | 0.584 | 403.2 |
| network/block-sparse | 0.1267 | 0.0633 | 0.569 | 402.8 |
| network/skip | 0.1542 | 0.0681 | 0.573 | 404.1 |
| network/residual | 0.1624 | 0.0609 | 0.613 | 403.8 |
| network/irregular | 0.1566 | 0.0759 | 0.597 | 404.8 |
| network/gated | 0.1971 | 0.0823 | 0.665 | 403.8 |
| network/hyperprior | 0.2686 | 0.1183 | 0.659 | 405.4 |
| tree/hard | 0.0941 | 0.0640 | 0.530 | 402.3 |
| tree/soft | 0.0917 | 0.0516 | 0.527 | 403.5 |
| tree/hard-pruned | 0.0964 | 0.0733 | 0.530 | 401.2 |
| tree/soft-pruned | 0.0809 | 0.0667 | 0.527 | 404.3 |
| tree/ensemble | 0.1570 | 0.0695 | 0.566 | 405.6 |
| graph/parents-tabiclv2 | 6.2402 | 0.3485 | 2.122 | 636.0 |
| graph/parents-mitra2 | 12.8767 | 0.5086 | 3.762 | 467.0 |
| graph/parents-extension | 6.3501 | 0.3205 | 2.122 | 639.3 |
| graph/pipeline | 8.3226 | 0.3862 | 3.016 | 593.4 |
| graph/source-i2 | 6.0029 | 0.4481 | 2.819 | 611.0 |
| fitted-tree/dt | 0.6497 | 0.2309 | 1.287 | 425.6 |
| fitted-tree/extra_trees | 0.6846 | 0.2449 | 1.293 | 426.1 |
| fitted-tree/rf | 0.6518 | 0.2324 | 1.299 | 425.6 |
| fitted-tree/gbdt | 0.7524 | 0.2168 | 1.293 | 424.8 |
| tree/direct-forest | 0.6065 | 0.1479 | 0.811 | 403.2 |

Reproduce using the existing environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
python3 scripts/run_check.py python scripts/bench_family_speed.py \
  --all-families --rows 1024 --features 64 --seeds 1 --limits production \
  --timeout 60 --rss-mib 4096 --out /tmp/family-1024-fresh.json
```

`run.json` retains source/script identities. Each case file retains array hashes,
actual shape, task identity, timings, archive-member sizes/hashes and process status.
`generation-times.csv` is the exportable table. This is not a GPU feeder verdict.
