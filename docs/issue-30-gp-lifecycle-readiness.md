# Direct GP lifecycle numerical and delivery witness

This packet directly exercises seven public recipe types that the observation
matrix did not directly request: `GPColumnRecipe`, `GPColumnTargetRecipe`,
`GPColumnTargetLink`, `GPRootDAGRecipe`, `GPRootCalibration`,
`GPRootCalibrationQuery` and `GPRootIntervention`. It establishes bounded numerical
and transport behavior for these cases, not completeness of every generator.

The retained [summary](examples/gp-lifecycle-readiness/summary.json) records
**86/86 passing cases** at production baseline `4a5083c`, with hashes of the exact
verifier files. Each per-case JSON retains all 16 actual and independently expected
target values, errors, conditional GP checks, exact identity checks and archive
hashes. Full local archives are written on reproduction. No tests are needed to
inspect the numerical receipt. Largest target residual was `8.88e-16`.

| Cases per seed | Construction | Independent expectation |
| --- | --- | --- |
| 1 | Realized GP-column population | Scalar frozen-target equations and independently recomputed calibration moments |
| 2 | Matched/fresh replacement linear target environments | `0.7*x0 - 0.2*x1 + 0.1`, preserving original calibration population |
| 4 | Quadratic then neural target links on each environment | Full nonsymmetric quadratic terms and scalar tanh hidden-layer equations |
| 36 | Raw/calibrated/query GP-root DAGs; functional/native/vector/converted runtimes; each with matched and fresh-population intervention | `2*x0 - x1`; intervention `-x0 + 4*x1`; calibrated cases retain the original independent fit mean and scale |

There are two construction seeds. All cases are zero-noise regression with 16
rows and two inputs; independent calibration populations have 32 rows. Conditional
RBF covariance is recomputed with scalar distances and `exp`; a scalar Cholesky
algorithm and explicit triangular sums independently check the stored factor and
its application to retained innovations. This does not call production GP, target
or graph evaluators. It proves conditional arithmetic, not the distribution or
seed trajectory of the retained innovations. The fit-population target moments
are recomputed from its retained values rather than trusting its saved constants.

A literal two-row covariance fixture has correlation 1/2 and innovations `(2,0)`,
so emitted values must be `(2,1)`. Singular duplicate locations and nonfinite
covariance geometry must reject. Every lifecycle also rejects the wrong bound
identity; it must not silently regenerate a different population. The verifier's
own tests corrupt GP values and distinguish target orientation and both quadratic
cross terms, confirming that successful decoding alone cannot satisfy it.

Every generated task is compared against a decoded recipe, saved/reloaded archive
and online stream, including scores, targets, inputs, split indices and provenance.
Resume produces no additional task. Online acknowledgement explicitly records zero
training use. This is delivery evidence, not an optimizer/checkpoint proof.

## Limits and reproduction

This is the finite RBF GP-column family, not every kernel supported by the separate
`GaussianProcessRecipe` family. Native/converted/vector graph fixtures use continuous
variables; categorical calibration, nonzero output noise, broad shapes/parameters,
all source hyperpriors and useful difficulty remain unqualified by this packet.
Source distribution equivalence remains NOT_VERIFIED and difficulty NOT_MEASURED.
No GPU, hosted run, training update or protected evaluation is performed.

CPU timings were taken during a concurrent exhaustive test run. They are retained
as contended elapsed observations, not throughput or scaling qualifications.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_check.py python scripts/verify_gp_lifecycle/run.py \
  --out /tmp/gp-lifecycle-readiness
```

Use a new directory for fresh persistence. `--limit N` explicitly requests a prefix
of the declared 86-case order and changes the planned-case denominator. The runner
stops at the first failing cell, retains the failure and exits nonzero; unsupported
or failing semantics are never silently counted as verified. This adds seven
bounded direct-type witnesses to the portfolio; it is not an all-generator pass.
