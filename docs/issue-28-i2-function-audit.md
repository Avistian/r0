# I2 function option audit

This maps all 30 required `I2.function` inventory records to current implementations
and numerical checks. The eight function families have both sampling plans and
materializers; they are not only catalog labels. This audit does not establish
complete TabICLv2 prior reproduction or latest-head full-suite acceptance.

Public entry points are `JointFunctionPrior`, `sample_joint_function`,
`materialize_joint_function`, `joint_function_realization_from_dict` and
`evaluate_frozen_function`. Implementations below are in `priors/lib/`.

| Inventory ID | Implemented behavior | Evidence / boundary |
| --- | --- | --- |
| I2.function.01 | MLP via `joint_mlp_realization.py` | Stage matrices, activations and their calibration inputs are retained. |
| I2.function.02 | Oblivious-tree ensemble via `joint_tree_realization.py` | Shared split per depth, strict split bits and frozen leaf tables. |
| I2.function.03 | Nearest-prototype discretization via `joint_discretization_realization.py` | Frozen calibration centers; ties select the first retained center. |
| I2.function.04 | `FrozenLinearFunction` | Output-by-input matrix orientation checked using basis inputs. |
| I2.function.05 | Quadratic constant term | Appended constant coordinate; zero input exposes the constant coefficient. |
| I2.function.06 | Quadratic linear terms | Both constant-coordinate cross terms participate, including nonsymmetric matrices. |
| I2.function.07 | Quadratic pair interactions | Full selected-coordinate quadratic form; opposite off-diagonal entries both contribute. |
| I2.function.08 | Product-spectrum GP features | Retained per-axis uniform spectral draws, phases and Gaussian output coefficients. |
| I2.function.09 | Radial-spectrum GP features | Retained radial magnitudes, normalized Gaussian directions and random projection. |
| I2.function.10 | EM soft cluster assignments | Stable soft assignments followed by a retained output linear map. |
| I2.function.11 | Two-child product | Both children evaluate the same inputs; complete left construction precedes right. |
| I2.function.12 | `JointFunctionPrior(functions="default")` | Expands to all eight families, preserving slot identity. |
| I2.function.13 | `functions="tabpfnv2"` | Expands to MLP, tree and discretization. |
| I2.function.14 | Explicit comma-separated family tokens | Order and duplicate slots retained; unsupported tokens reject. |
| I2.function.15 | Optional MLP beginning activation | Named Boolean choice and corresponding stage retained. |
| I2.function.16 | Optional MLP ending activation | Independently selected; one-layer and deeper networks checked. |
| I2.function.17 | Bias-free linear maps | Matrix-only linear record; no implicit intercept. Quadratic constants remain separate. |
| I2.function.18 | Variability-weighted split coordinates | Specifically population standard deviation, floored at `1e-8`, not squared variance. Nonfinite deviations use the declared floor. |
| I2.function.19 | Calibration-row tree thresholds | Row indices retained; thresholds must equal the selected coordinate values. |
| I2.function.20 | Gaussian leaf vectors | Raw draws retained with tree/depth/output geometry. |
| I2.function.21 | Tree ensemble mean | Independent traversal oracle checks strict thresholds and averaging. |
| I2.function.22 | Observed prototype centers | Selected calibration rows, full permutation and one-row special case retained. |
| I2.function.23 | Linear-projected prototype outputs | Center-by-matrix multiplication is frozen and checked at selected centers. |
| I2.function.24 | Lp prototype distances | Positive quasi-distance exponents supported; exact ties and large-distance distinctions checked. |
| I2.function.25 | Random GP input projection | Radial branch retains a Gaussian factor, positive weights and scale. Product branch remains distinct. |
| I2.function.26 | Quadratic 20-input limit | Above width 20, retain the full input permutation and use its first 20 entries; smaller inputs preserve order. |
| I2.function.27 | EM distance exponent | Retained `distance_p` controls coordinate-distance aggregation. |
| I2.function.28 | EM powered-distance exponent | Retained `distance_q` controls the scaled-distance penalty. |
| I2.function.29 | EM variable log-width spread | Per-component Gaussian draws and spread factor determine positive exponential scales. |
| I2.function.30 | Restricted product children | I2 product children are GP, tree, discretization, linear or quadratic. The broader Kumo product is separately named. |

## Numerical and lifecycle evidence

The focused checks cover selectors and named decision binding, literal linear and
quadratic values, a tree oracle that independently draws split coordinates,
threshold rows and leaves, both GP spectra, prototype center ordering/ties, and
EM probabilities calculated from scalar distances and normalization constants.
The EM oracle explicitly distinguishes its normalization constant from an
incorrect dimension-multiplied alternative. MLP checks exercise beginning/ending
activation flags across layer counts and matrix families. Product replay checks
all 25 ordered cheap-family pairs and rollback after a successful left child.

Relevant files are `test_joint_function_plans.py`, `test_joint_function_realization.py`,
`test_joint_tree_realization.py`, `test_joint_rff_realization.py`,
`test_joint_discretization_realization.py`, `test_joint_em_realization.py`,
`test_joint_mlp_realization.py`, `test_joint_product_realization.py` and
`test_frozen_functions.py`. The audit also retains a directly worked two-coordinate
quadratic interaction check, separate from the test suite.

`joint_graph_materialization.py` calls these materializers on the actual declared
mechanism plans. For fitted functions it constructs calibration inputs from the
already realized ancestor prefix and retains a calibration receipt. This is more
than a standalone function API, but its frozen independent-calibration lifecycle
is an explicit adaptation. It is not upstream per-incoming-batch recalibration.
Standalone calibration labels alone do not prove sample independence.

Resource admission, complete raw/derived-array binding and transactional rollback
are part of the checked components. Source task mixture weights, every possible
whole-graph composition and downstream quality are outside this audit's proof.
Raw output is gitignored under `docs/evidence/issue-28-i2-function-matrix-audit/`.
The remaining I2 categories and full #28–30 scope remain open.

## Extended numerical verification

At baseline `d02b3df`, with the additional checks in this increment, all **118
focused tests passed** across the eight plan/realization test files above
(excluding `test_frozen_functions.py`). Raw output is gitignored under
`docs/evidence/issue-28-i2-function-audit/focused.log`. The earlier audit and its
retained evidence remain valid historical records, not newly counted work.

The quadratic oracle now isolates the pair interaction using a four-point finite
difference, checks widths 3/19/20/21/37, and verifies exact invariance when omitted
coordinates above the 20-input cap change by a million. This distinguishes actual
input exclusion from merely capped metadata. Constant and single-coordinate
terms and raw permutation-before-matrix order remain checked separately.

The EM scalar-distance oracle now checks unseen query rows as well as calibration
assignments, across PCG64, PCG64DXSM, MT19937, Philox and SFC64. It independently
reconstructs anchor rows, Gaussian jitter/spread, assignment normalization and
output values, and checks raw/fit stream tails. Named plan choices remain fixed;
this is not every named-prior/engine combination. The incorrect dimension-factor
counterexample remains in the test.

No generator source changed. Full-suite acceptance, Colab execution and campaign
scale/diversity qualification remain separate. Other I2 groups already have
[matrix](issue-28-i2-matrix-audit.md),
[category](issue-28-i2-category-audit.md) and
[activation](issue-28-i2-activation-audit.md) audits; use their recorded boundaries
when looking for remaining gaps rather than treating these groups as unaudited.
UI/explorer work remains deferred to #126.
