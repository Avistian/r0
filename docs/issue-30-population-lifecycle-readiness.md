# Row-owned population lifecycle numerical and delivery witness

This verifier exercises seven public recipe types: `RecursivePopulationRecipe`,
`RecursivePopulationIntervention`, `RecursivePopulationGraph`,
`RecursivePopulationGraphIntervention`, `CalibratedPopulationGraph`,
`CalibratedPopulationQuery` and `CalibratedPopulationIntervention`. It checks
conditional tree arithmetic and lifecycle transport, not every generator or a
complete source-paper prior.

The retained [summary](examples/population-lifecycle-readiness/summary.json) and
per-case JSON record **90/90 passing cases** and preserve actual and independently expected targets, identity checks,
archive hashes and exact verifier-file hashes. The runner writes full local
archives for inspection on reproduction. Production baseline is `4a5083c`. Maximum target residual was 8.88e-16.

| Cases per construction seed | Independent expectation |
| --- | --- |
| 9 plain populations: regression, binary and three-class; each raw, matched intervention and fresh population | Row-owned forest traversal, regression mean, first-tree majority tie; parent equations `(x0 + 2*x1, x1)` and hard root clamp `x0=7` |
| 36 graph populations: functional/native/vector/converted; raw/calibrated/query; each base, matched and fresh-population intervention | Row-owned forest output followed by `3*x`; soft target intervention changes it to `6*x`; calibration retains original independently recomputed fit moments |

Two construction seeds give 90 planned cases. Each task has 16 rows, while
calibration populations have 32. The scalar oracle traverses each retained tree
using `<=` and averages regression leaves or resolves classification votes. It
never calls production tree evaluators. Graph cases use continuous nodes and
zero target noise. Tests use literal trees to distinguish equality at a threshold,
row ownership and first-tree tie-breaking from choosing the smallest class.

Every case compares generated output with its decoded recipe, saved/reloaded
archive and online task, including provenance and split indices. A wrong bound
identity must reject. Resume must generate zero additional tasks. Online
acknowledgements explicitly record no training use. Malformed depth bounds and
nonfinite leaf parameters must reject.

## Limits and reproduction

Conditional arithmetic is checked given retained forests and population bindings;
this is not an independent reproduction of their RNG trajectory or source sampling
law. Native/vector/converted cases cover continuous variables only. Other forest
depths, categorical graph nodes, noise laws, all intervention combinations and
useful difficulty remain unqualified. Source distribution equivalence remains
NOT_VERIFIED; difficulty remains NOT_MEASURED. No training update, GPU run or hosted
execution is performed. Timing is contended local CPU elapsed time, not throughput.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_check.py python scripts/verify_population_lifecycle/run.py \
  --out /tmp/population-lifecycle-readiness
```

Use a new directory for fresh persistence. `--limit N` explicitly requests a prefix
of the declared 90-case order. The runner stops at the first failing cell; failing
or unsupported semantics are never silently counted as verified.
