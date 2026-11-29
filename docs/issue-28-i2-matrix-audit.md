# I2 matrix option audit

This maps all 18 required `I2.matrix` records. Joint sampling, authored numerical
constructions and older exploration profiles are separate entry points. Where
one path implements a paper variant and another implements a code variant, this
table preserves that distinction rather than declaring the paths interchangeable.

| Inventory ID | Implemented behavior | Evidence / boundary |
| --- | --- | --- |
| I2.matrix.01 | `GaussianWeights` and joint Gaussian matrix realization | Raw Gaussian matrix; joint sampling adds its explicit jitter/normalization wrapper. |
| I2.matrix.02 | `ImportanceWeights` | Per-row positive weights multiply Gaussian entries before normalization. |
| I2.matrix.03 | `ImportanceFactorizedWeights` | Gaussian factors around a retained positive diagonal vector. |
| I2.matrix.04 | `LaplaceKernelWeights` | Signed exponential Euclidean-distance cross-kernel, not a promised PSD Gram matrix. |
| I2.matrix.05 | `TransformedWeights` | Activation applied to a flattened complete child matrix, then jitter. |
| I2.matrix.06 | Default five-family selector | `JointMatrixPrior` and `sample_joint_matrix` expose Gaussian, importance, factorized, kernel and transformed families. |
| I2.matrix.07 | Gaussian-only selector | `JointMatrixPrior(families=("gaussian",))`; a separate Gaussian-only causal profile also exists. |
| I2.matrix.08 | Gaussian-mixture kernel points | Joint kernel plans retain a shared mixture point cloud and slices for each matrix member. |
| I2.matrix.09 | Random-covariance kernel points | `KernelPointCloud(law="random-covariance")`, authored kernel matrices and the generic matrix sampler. The joint source-code kernel selector remains Gaussian-mixture only. |
| I2.matrix.10 | Independent matrix-entry signs | Joint kernel realization retains signs of per-entry Gaussian draws; zero remains representable. |
| I2.matrix.11 | Nonrecursive activation-matrix children | A transformed matrix selects a simple child; transformed children cannot recursively contain transformed matrices. |
| I2.matrix.12 | Activation-matrix Gaussian jitter | Retained transformed-stage jitter at scale `1e-3`. |
| I2.matrix.13 | Top-level Gaussian jitter | Retained normalized-wrapper jitter at scale `1e-6`; transformed children also retain their own wrapper. |
| I2.matrix.14 | Row normalization | Each row divides by epsilon plus its Euclidean norm, with epsilon `1e-6` in the joint source path. |
| I2.matrix.15 | Shuffled polynomial-decay positive weights | `PolynomialWeightVector` retains decay and permutation; source plans and local exploration laws stay distinct. |
| I2.matrix.16 | Log-Gaussian positive-weight perturbations | Retained Gaussian draws and log-noise scale, including documented float64 underflow behavior. |
| I2.matrix.17 | Uniform positive weights | `UniformWeightVector`; explicit uniform family in joint weight/matrix plans. |
| I2.matrix.18 | Gaussian-factor interpretation | Factor product uses inner width `min(rows, columns)` and positive weights; it is not an SVD or a rank certificate. |

## Checks and composition boundaries

`test_joint_matrix_plans.py` independently reconstructs raw Gaussian, importance
and factorized batches, including draw order and normalization. Its transformed
case works through flattened softmax, child jitter, transformed jitter and outer
jitter, checking both values and final RNG state. The kernel check independently
computes distances and signed exponentials from the retained cloud slices.
All five joint families have decoding, binding and resource-limit checks.

`test_kernel_weights.py` includes a worked 3–4–5 distance and a generated-task
roundtrip for a random-covariance point construction. `test_causal_weights.py`
checks positive-vector laws, permutations, factor products, generated projections
and extreme representable arithmetic. `test_joint_weight_plans.py` checks shared
preferences and source batch parameter order. `test_transformed_weights.py`
checks whole-matrix channel coupling. `test_source_matrix_sampling.py` exercises
matrix/node activation sharing and the public sampled causal profiles.

The random-covariance option is implemented, but adding it to a joint matrix
prior would require an explicit new choice and binding contract. The current
joint code profile deliberately does not invent that source choice. Generic
exploration profiles can choose between mixture and covariance laws using
explicit local sampling probabilities; those probabilities are not claimed as
the complete paper hyperprior.

These components are used inside source function plans and causal graph paths.
This audit establishes mapped numerical options and their stated integration
boundaries, not every full source-profile combination, exact upstream RNG behavior,
or measured large-scale diversity. Joint matrices retain output-by-input function
orientation; authored causal projections have their own documented orientation.
Do not exchange the records merely because their arrays have compatible shapes.

The focused evidence is retained under ignored
`docs/evidence/issue-28-i2-function-matrix-audit/`. The inventory records are tracking
units, not 18 independently distinct algorithms or a whole-issue completion count.
