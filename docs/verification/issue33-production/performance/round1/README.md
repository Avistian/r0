# First optimization round: identical draws

Three alternating before/after trials per family at **1,024 rows × 64 features**,
regression, seed 173, one numerical thread. These are the 17 families above one
second in the earlier census. Every trial retained identical arrays, recipe and
task identity, and every archive member hash. No dimensions, random laws, limits
or validation coverage were reduced.

| Family | Before median (s) | After median (s) | Speedup | All after trials <1 s |
| --- | ---: | ---: | ---: | --- |
| graph/em | 2.014 | 1.533 | 1.31× | No |
| analytic/composition | 2.155 | 2.193 | 0.98× | No |
| graph/disc | 3.861 | 2.221 | 1.74× | No |
| graph/lin | 4.633 | 1.875 | 2.47× | No |
| graph/mlp | 4.453 | 2.077 | 2.14× | No |
| graph/gp | 5.189 | 5.230 | 0.99× | No |
| graph/source-i2 | 6.145 | 3.509 | 1.75× | No |
| graph/parents-tabiclv2 | 6.292 | 2.569 | 2.45× | No |
| graph/parents-extension | 6.252 | 2.486 | 2.52× | No |
| graph/mixed | 6.987 | 2.400 | 2.91× | No |
| graph/attachment | 7.898 | 2.455 | 3.22× | No |
| graph/pipeline | 8.053 | 3.458 | 2.33× | No |
| graph/motif | 10.571 | 5.589 | 1.89× | No |
| graph/parents-mitra2 | 13.115 | 3.550 | 3.69× | No |
| graph/prod | 16.379 | 10.995 | 1.49× | No |
| graph/quad | 33.265 | 14.147 | 2.35× | No |
| analytic/gp | 21.792 | 19.899 | 1.10× | No |

**None of these formerly slow draws reached one second.** Composition and graph/GP
show no meaningful improvement; do not generalize the strongest speedup to all
families. Times include generation and full validation, excluding imports, output
hashing and serialization. Those stages are retained separately in each raw JSON.
Three repeats of one fixed draw are descriptive, not coverage of all seeds, shapes
or task types. This is CPU evidence, not A100 supply qualification.

The immutable source identities and exact driver hash are in [report.json](report.json).
The baseline is `986087e545fe4e89ffefd09cf44d972c504354d3`; the candidate starts at
`25a073d9` plus [the retained runtime patch](source.patch). The patch includes the
ambient Decimal-context repair and releasing blocked GP allocations before dense
error replay. Final source must retain that content when reproducing.

Use `scripts/compare_generation_speed.py` with separate before/after checkouts,
the families in this table, `--rows 1024 --features 64 --seed 173 --repeats 3`.
It reuses the existing bounded worker (4 GiB RSS, 120 s per worker), stops on a
failure or identity mismatch, and checks that sources did not change mid-run.

The initial partial run was stopped when a separate review found the ambient
rounding/trap regression. It remains local under `/tmp/r0-slow-families-paired`;
only the fresh corrected packet is tabulated here. No rejected diagnostic is
counted as successful timing evidence.

The user requested a second optimization round and the closest feasible official
TabICLv2 comparison. Those results are separate; historical 0.22/0.19 s reference
figures have different workloads and worker counts and are not a fair divisor for
this table.
