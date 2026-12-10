# Colab archive analysis

Archive SHA-256: `4a9bdb21b53466494a1f8e538cd9dc997496a24ac42e8c71fcae90bbebaba78a`

Manifest SHA-256: `bf75240843fd04b80186c5b55e78982648ee9f0cb15a9a5a4a41e5cc7a8de28f`

Read directly from the supplied ZIP without extracting or changing it. No training or checkpoint continuation performed.

## Independent checks

- The 256 binary held-out episodes are identical across all seeds and both evaluation phases.
- Maximum difference between recomputed cross-entropy and stored loss: 1.88702182e-07.
- Maximum difference between saved oracle probabilities and Beta(1,1) posterior (k+1)/10: 1.11022302e-16.

| Seed | Initial CE | Final CE | Prior CE | Oracle CE | Improvement over prior |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3201 | 0.809784 | 0.704209 | 0.693147 | 0.562166 | -1.60% |
| 3202 | 1.581723 | 0.583127 | 0.693147 | 0.562166 | 15.87% |
| 3203 | 0.716332 | 0.663924 | 0.693147 | 0.562166 | 4.22% |

## Final class-1 probabilities

| Ones among 8 context labels | Exact posterior | Seed 3201 | Seed 3202 | Seed 3203 |
| --- | ---: | ---: | ---: | ---: |
| 0 | 0.10 | 0.1898 | 0.1119 | 0.1473 |
| 1 | 0.20 | 0.2048 | 0.1380 | 0.4438 |
| 2 | 0.30 | 0.2232 | 0.1915 | 0.6406 |
| 3 | 0.40 | 0.2446 | 0.2934 | 0.7141 |
| 4 | 0.50 | 0.2704 | 0.4290 | 0.7629 |
| 5 | 0.60 | 0.3037 | 0.5653 | 0.8044 |
| 6 | 0.70 | 0.3468 | 0.7237 | 0.8408 |
| 7 | 0.80 | 0.3982 | 0.8106 | 0.8686 |
| 8 | 0.90 | 0.4559 | 0.8196 | 0.8932 |

The failure is retained: median prior improvement is 4.216%, below 5%. All seeds improve on initialization, but their final class probabilities remain inconsistently calibrated. Seed 3201 is biased toward class 0 and seed 3203 toward class 1. This is an observed endpoint pattern, not proof of a particular optimizer or architecture defect.

Next diagnosis should inspect existing checkpoint trajectories and shared-head/task interactions before proposing a separately specified experiment. Do not select an earlier best checkpoint to replace this final-checkpoint acceptance result.

## Checkpoint integrity and diagnostic limitation

All 17 complete snapshot manifests and payload hashes checked successfully; invalid snapshots: 0.
Each learning run retains two identical step-800 snapshots. There is no earlier learning checkpoint in this archive to compare with the final model. The scheduled checkpoint and unconditional final checkpoint coincide, so retention of two directories removes the earlier boundary. This limits retrospective diagnosis; it does not explain the binary learning failure.
