# Local verification receipt

Verified on 2026-12-11 in the issue-33 checkout, using the existing r0 virtual
environment. Runtime source and HEAD were held fixed throughout these checks;
only documentation changed afterward. No A100 or cloud execution was performed.

| Check | Result |
| --- | --- |
| `make check` | 4,288 passed, 1 skipped, 6 deselected; static checks passed |
| `make smoke` | PASS, including exact interrupted/recovered state |
| `make test-all TEST_JOBS=8` | 9,385 passed, 1 skipped; 9,386 cases assigned exactly once across eight shards |
| `make eval-smoke` | Not available: this checkout has no `eval` CLI command |

The smoke used the CPU v1-constant profile. Its 100-step overfit losses were:

| Task | Initial loss | Final loss |
| --- | ---: | ---: |
| Regression | 0.20489564 | 0.00779297 |
| Binary | 1.01196468 | 0.00004971 |
| Multiclass | 1.79978967 | 0.00007844 |

These checks establish local behavior and recovery, not learning acceptance, GPU
memory fit, sustained supply, or competitive predictive quality. The smoke used
211 physical verification updates, 14.686 seconds of charged time and peak RSS
543,285,248 bytes.

## Exhaustive shards

| Shard | Passed | Skipped | Exit |
| --- | ---: | ---: | ---: |
| 0 | 1287 | 1 | 0 |
| 1 | 1142 | 0 | 0 |
| 2 | 1200 | 0 | 0 |
| 3 | 1156 | 0 | 0 |
| 4 | 1009 | 0 | 0 |
| 5 | 1100 | 0 | 0 |
| 6 | 1246 | 0 | 0 |
| 7 | 1245 | 0 | 0 |

See [review findings and repairs](review.md), the
[48-family timing table](generation-1024/README.md), and the
[production guide](../../issue33-production-supply.md) for scope and remaining
hardware qualification.
