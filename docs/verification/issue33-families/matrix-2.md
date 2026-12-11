# Finite CPU census, part 2

Times are milliseconds per dataset on the local CPU; shapes are configured rows × features.
`generate` includes producer provenance validation; `validate` is an additional
caller replay. All four stages are present on both sides. Ratios above 1 are
faster; these three-task medians are descriptive, not significance tests.

| Case | Rows × features | Generate before ms | Generate after ms | Replay ms | Hash ms | Episode ms | Total before/after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| graph/parents-tabiclv2/binary | 16 × 3 | 1596.632 | 1191.772 | 368.823 | 45.353 | 0.216 | 1.31 |
| graph/parents-tabiclv2/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/pipeline/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/pipeline/binary | 16 × 3 | 2578.042 | 1951.226 | 701.007 | 37.215 | 0.237 | 1.27 |
| graph/pipeline/multiclass | 16 × 3 | 4872.435 | 3879.764 | 1205.514 | 155.210 | 0.149 | 1.25 |
| graph/prod/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/prod/binary | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/prod/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/quad/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/quad/binary | 16 × 3 | 703.971 | 680.534 | 204.246 | 7.186 | 0.121 | 1.04 |
| graph/quad/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/source-i2/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/source-i2/binary | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/source-i2/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/tree/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/tree/binary | 16 × 3 | 737.363 | 630.713 | 187.017 | 27.310 | 0.105 | 1.16 |
| graph/tree/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| network/block-sparse/regression | 16 × 3 | 31.597 | 25.935 | 10.558 | 1.059 | 0.065 | 1.21 |
| network/block-sparse/binary | 16 × 3 | 28.292 | 33.668 | 8.646 | 1.355 | 0.123 | 0.89 |
| network/block-sparse/multiclass | 16 × 3 | 28.757 | 28.410 | 8.890 | 1.087 | 0.114 | 1.05 |
| network/dense/regression | 16 × 3 | 27.561 | 29.138 | 11.117 | 1.092 | 0.082 | 0.97 |
| network/dense/binary | 16 × 3 | 27.921 | 25.511 | 10.411 | 1.055 | 0.078 | 1.04 |
| network/dense/multiclass | 16 × 3 | 30.790 | 29.050 | 9.732 | 1.123 | 0.072 | 1.14 |
| network/gated/regression | 16 × 3 | 70.571 | 77.669 | 29.812 | 4.393 | 0.135 | 0.93 |
| network/gated/binary | 16 × 3 | 72.774 | 69.376 | 23.033 | 3.278 | 0.119 | 1.19 |
| network/gated/multiclass | 16 × 3 | 72.333 | 76.379 | 26.090 | 3.710 | 0.125 | 0.95 |
| network/hyperprior/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| network/hyperprior/binary | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| network/hyperprior/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| network/individual-sparse/regression | 16 × 3 | 32.362 | 33.126 | 11.332 | 1.708 | 0.117 | 0.95 |
| network/individual-sparse/binary | 16 × 3 | 33.574 | 30.090 | 12.843 | 1.221 | 0.075 | 1.03 |
| network/individual-sparse/multiclass | 16 × 3 | 35.721 | 32.812 | 10.303 | 1.307 | 0.086 | 1.08 |
| network/irregular/regression | 16 × 3 | 25.402 | 33.875 | 13.370 | 1.147 | 0.084 | 0.70 |
| network/irregular/binary | 16 × 3 | 34.709 | 27.301 | 10.300 | 1.034 | 0.117 | 1.17 |
| network/irregular/multiclass | 16 × 3 | 27.742 | 24.332 | 8.580 | 0.749 | 0.076 | 1.14 |
| network/mixed/regression | 16 × 3 | 45.464 | 44.875 | 14.420 | 1.694 | 0.080 | 1.06 |
| network/mixed/binary | 16 × 3 | 72.342 | 75.468 | 27.475 | 2.876 | 0.118 | 0.93 |
| network/mixed/multiclass | 16 × 3 | 51.717 | 57.807 | 22.763 | 2.699 | 0.086 | 0.92 |
| network/residual/regression | 16 × 3 | 42.789 | 45.743 | 16.679 | 2.908 | 0.076 | 0.92 |
| network/residual/binary | 16 × 3 | 46.805 | 49.810 | 16.327 | 1.769 | 0.100 | 0.97 |
| network/residual/multiclass | 16 × 3 | 54.782 | 49.341 | 15.264 | 2.476 | 0.094 | 1.03 |
| network/skip/regression | 16 × 3 | 34.708 | 32.699 | 11.574 | 1.105 | 0.086 | 1.13 |
| network/skip/binary | 16 × 3 | 31.239 | 35.276 | 12.048 | 1.252 | 0.097 | 0.92 |
| network/skip/multiclass | 16 × 3 | 32.185 | 37.963 | 12.863 | 1.281 | 0.102 | 0.88 |
| tree/direct-forest/regression | 16 × 3 | 87.397 | 81.187 | 35.910 | 1.657 | 0.121 | 1.02 |
| tree/direct-forest/binary | 16 × 3 | 55.819 | 65.172 | 34.875 | 2.252 | 0.170 | 0.81 |
| tree/direct-forest/multiclass | 16 × 3 | 52.405 | 49.774 | 26.264 | 1.061 | 0.127 | 1.01 |
| tree/ensemble/regression | 16 × 3 | 32.724 | 34.819 | 13.883 | 2.190 | 0.151 | 0.90 |
| tree/ensemble/binary | 16 × 3 | 17.802 | 23.780 | 8.470 | 1.010 | 0.096 | 0.76 |
| tree/ensemble/multiclass | 16 × 3 | 56.813 | 67.850 | 19.049 | 2.710 | 0.090 | 0.90 |
| tree/hard/regression | 16 × 3 | 10.707 | 12.251 | 3.362 | 0.674 | 0.069 | 0.92 |
| tree/hard/binary | 16 × 3 | 16.554 | 18.141 | 5.211 | 0.887 | 0.089 | 0.93 |
| tree/hard/multiclass | 16 × 3 | 16.932 | 23.401 | 6.168 | 1.240 | 0.089 | 0.75 |
| tree/hard-pruned/regression | 16 × 3 | 10.604 | 10.236 | 4.050 | 0.730 | 0.073 | 0.99 |
| tree/hard-pruned/binary | 16 × 3 | 15.135 | 18.351 | 4.483 | 0.901 | 0.095 | 0.87 |
| tree/hard-pruned/multiclass | 16 × 3 | 16.840 | 15.988 | 4.931 | 1.015 | 0.083 | 0.98 |
| tree/soft/regression | 16 × 3 | 6.660 | 8.496 | 3.060 | 0.456 | 0.083 | 0.74 |
| tree/soft/binary | 16 × 3 | 10.793 | 14.467 | 3.467 | 0.588 | 0.081 | 0.78 |
| tree/soft/multiclass | 16 × 3 | 11.230 | 11.086 | 3.324 | 0.547 | 0.062 | 1.02 |
| tree/soft-pruned/regression | 16 × 3 | 10.861 | 6.840 | 2.103 | 0.311 | 0.060 | 1.57 |
| tree/soft-pruned/binary | 16 × 3 | 10.599 | 11.565 | 3.218 | 0.449 | 0.095 | 1.03 |
| tree/soft-pruned/multiclass | 16 × 3 | 14.941 | 13.417 | 3.530 | 0.619 | 0.076 | 1.04 |
| reference/linear-regression | 32 × 4 | 0.337 | 0.430 | 0.038 | 0.077 | 0.139 | 0.89 |
| reference/linear-binary | 32 × 4 | 0.755 | 0.856 | 0.037 | 0.099 | 0.145 | 0.91 |
| reference/linear-multiclass | 32 × 4 | 0.922 | 0.547 | 0.031 | 0.085 | 0.118 | 1.64 |
| reference/polynomial | 32 × 4 | 1.644 | 1.832 | 0.051 | 0.102 | 0.128 | 0.93 |
| reference/smooth | 32 × 4 | 1.564 | 2.085 | 0.059 | 0.154 | 0.163 | 0.65 |
| reference/fourier | 32 × 4 | 1.212 | 1.092 | 0.030 | 0.115 | 0.093 | 1.14 |
| reference/composite | 128 × 8 | 4.157 | 4.715 | 0.119 | 0.268 | 0.433 | 0.94 |
| reference/exact-gp | 128 × 8 | 9.748 | 12.134 | 0.085 | 0.992 | 0.499 | 0.84 |
| reference/functional-affine | 32 × 2 | 1.403 | 1.256 | 0.116 | 0.178 | 0.078 | 1.09 |
| reference/native-softmax | 32 × 2 | 1.867 | 1.705 | 0.179 | 0.221 | 0.099 | 1.07 |
| reference/frozen-network | 32 × 3 | 7.193 | 7.714 | 0.881 | 0.632 | 0.110 | 0.92 |
| supply/smooth | 16 × 2 | 0.947 | 0.890 | 0.114 | 0.080 | 0.087 | 1.19 |
| supply/noisy | 128 × 8 | 1.310 | 1.286 | 0.111 | 0.115 | 0.352 | 1.19 |
| supply/binary | 128 × 8 | 3.053 | 3.138 | 0.098 | 0.294 | 0.432 | 1.02 |
| supply/multiclass | 128 × 8 | 1.881 | 2.128 | 0.118 | 0.140 | 0.364 | 1.12 |
| supply/forest | 128 × 2 | 69.299 | 68.614 | 42.462 | 2.216 | 0.331 | 0.91 |
| supply/gp | 16 × 2 | 0.725 | 0.829 | 0.053 | 0.391 | 0.068 | 0.86 |
| supply/categorical | 16 × 2 | 3.416 | 2.298 | 0.257 | 0.246 | 0.077 | 1.40 |
| supply/missing | 128 × 8 | 2.369 | 2.998 | 0.288 | 0.270 | 0.642 | 0.89 |
