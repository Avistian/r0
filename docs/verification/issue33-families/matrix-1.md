# Finite CPU census, part 1

Times are milliseconds per dataset on the local CPU; shapes are configured rows × features.
`generate` includes producer provenance validation; `validate` is an additional
caller replay. All four stages are present on both sides. Ratios above 1 are
faster; these three-task medians are descriptive, not significance tests.

| Case | Rows × features | Generate before ms | Generate after ms | Replay ms | Hash ms | Episode ms | Total before/after |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| analytic/composition/regression | 16 × 3 | 196.284 | 162.097 | 3.529 | 5.777 | 0.111 | 1.21 |
| analytic/composition/binary | 16 × 3 | 596.056 | 552.896 | 7.391 | 49.546 | 0.198 | 1.07 |
| analytic/composition/multiclass | 16 × 3 | 150.215 | 138.856 | 3.848 | 23.414 | 0.152 | 1.08 |
| analytic/gp/regression | 16 × 3 | 56.815 | 63.004 | 5.523 | 1.186 | 0.082 | 0.94 |
| analytic/gp/binary | 16 × 3 | 52.754 | 59.010 | 4.130 | 1.337 | 0.074 | 0.89 |
| analytic/gp/multiclass | 16 × 3 | 235.181 | 211.255 | 4.859 | 1.735 | 0.076 | 1.12 |
| analytic/grouped/regression | 16 × 3 | 3.438 | 2.866 | 1.060 | 0.182 | 0.068 | 1.23 |
| analytic/grouped/binary | 16 × 3 | 3.044 | 3.066 | 1.157 | 0.181 | 0.062 | 1.12 |
| analytic/grouped/multiclass | 16 × 3 | 5.159 | 2.892 | 1.056 | 0.206 | 0.061 | 1.52 |
| analytic/linear/regression | 16 × 3 | 2.296 | 2.178 | 0.973 | 0.155 | 0.063 | 1.04 |
| analytic/linear/binary | 16 × 3 | 2.270 | 2.792 | 0.952 | 0.159 | 0.060 | 0.90 |
| analytic/linear/multiclass | 16 × 3 | 2.666 | 2.382 | 0.961 | 0.164 | 0.061 | 0.95 |
| analytic/periodic/regression | 16 × 3 | 4.251 | 3.729 | 1.004 | 0.204 | 0.059 | 1.12 |
| analytic/periodic/binary | 16 × 3 | 4.677 | 4.573 | 0.984 | 0.268 | 0.062 | 1.01 |
| analytic/periodic/multiclass | 16 × 3 | 8.792 | 5.284 | 1.099 | 0.367 | 0.072 | 1.44 |
| analytic/polynomial/regression | 16 × 3 | 3.073 | 3.853 | 1.273 | 0.220 | 0.074 | 0.86 |
| analytic/polynomial/binary | 16 × 3 | 4.908 | 4.253 | 1.218 | 0.223 | 0.063 | 1.13 |
| analytic/polynomial/multiclass | 16 × 3 | 3.294 | 4.349 | 1.319 | 0.237 | 0.078 | 0.75 |
| analytic/quadratic/regression | 16 × 3 | 4.354 | 3.807 | 1.103 | 0.567 | 0.060 | 1.21 |
| analytic/quadratic/binary | 16 × 3 | 4.762 | 4.848 | 1.437 | 0.453 | 0.087 | 0.93 |
| analytic/quadratic/multiclass | 16 × 3 | 5.363 | 3.673 | 1.032 | 0.862 | 0.061 | 1.38 |
| analytic/radial/regression | 16 × 3 | 4.108 | 3.924 | 1.165 | 0.243 | 0.061 | 1.23 |
| analytic/radial/binary | 16 × 3 | 46.680 | 33.950 | 1.070 | 2.693 | 0.095 | 1.33 |
| analytic/radial/multiclass | 16 × 3 | 11.262 | 14.095 | 1.148 | 5.195 | 0.074 | 0.86 |
| analytic/rff/regression | 16 × 3 | 80.465 | 53.966 | 1.104 | 1.782 | 0.107 | 1.50 |
| analytic/rff/binary | 16 × 3 | 219.147 | 188.665 | 1.045 | 13.649 | 0.106 | 1.15 |
| analytic/rff/multiclass | 16 × 3 | 12.013 | 13.540 | 1.018 | 1.323 | 0.070 | 0.92 |
| analytic/sinusoidal/regression | 16 × 3 | 29.769 | 29.431 | 1.200 | 2.727 | 0.085 | 1.09 |
| analytic/sinusoidal/binary | 16 × 3 | 4.120 | 4.273 | 1.356 | 0.275 | 0.078 | 1.01 |
| analytic/sinusoidal/multiclass | 16 × 3 | 22.639 | 14.332 | 1.098 | 1.414 | 0.065 | 1.57 |
| causal/forward/regression | 16 × 3 | 8.714 | 9.454 | 2.226 | 0.253 | 0.065 | 1.03 |
| causal/forward/binary | 16 × 3 | 10.135 | 9.838 | 3.998 | 0.391 | 0.065 | 1.00 |
| causal/forward/multiclass | 16 × 3 | 9.970 | 7.338 | 2.876 | 0.294 | 0.061 | 1.43 |
| causal/layered/regression | 16 × 3 | 11.103 | 9.695 | 3.491 | 0.330 | 0.062 | 1.28 |
| causal/layered/binary | 16 × 3 | 14.091 | 14.943 | 5.397 | 0.631 | 0.119 | 0.95 |
| causal/layered/multiclass | 16 × 3 | 9.736 | 8.287 | 2.956 | 0.352 | 0.073 | 1.24 |
| causal/redirection/regression | 16 × 3 | 11.992 | 8.998 | 3.613 | 0.360 | 0.061 | 1.37 |
| causal/redirection/binary | 16 × 3 | 12.161 | 14.475 | 4.630 | 0.424 | 0.079 | 0.94 |
| causal/redirection/multiclass | 16 × 3 | 17.865 | 11.786 | 4.715 | 0.439 | 0.156 | 1.35 |
| fitted-tree/dt/regression | 16 × 3 | 36.465 | 23.928 | 6.713 | 0.937 | 0.097 | 1.40 |
| fitted-tree/dt/binary | 16 × 3 | 26.918 | 20.210 | 6.586 | 0.703 | 0.092 | 1.25 |
| fitted-tree/dt/multiclass | 16 × 3 | 23.920 | 18.718 | 6.021 | 0.978 | 0.088 | 1.29 |
| fitted-tree/extra_trees/regression | 16 × 3 | 25.257 | 28.732 | 9.535 | 1.338 | 0.134 | 0.95 |
| fitted-tree/extra_trees/binary | 16 × 3 | 23.208 | 22.728 | 8.330 | 0.756 | 0.090 | 1.03 |
| fitted-tree/extra_trees/multiclass | 16 × 3 | 22.712 | 23.077 | 7.460 | 1.014 | 0.074 | 0.97 |
| fitted-tree/gbdt/regression | 16 × 3 | 25.317 | 25.664 | 8.200 | 1.005 | 0.098 | 1.04 |
| fitted-tree/gbdt/binary | 16 × 3 | 34.274 | 24.442 | 10.904 | 1.060 | 0.149 | 1.18 |
| fitted-tree/gbdt/multiclass | 16 × 3 | 38.346 | 37.466 | 10.082 | 1.338 | 0.100 | 1.04 |
| fitted-tree/rf/regression | 16 × 3 | 28.639 | 28.494 | 9.542 | 1.341 | 0.131 | 1.10 |
| fitted-tree/rf/binary | 16 × 3 | 25.356 | 25.121 | 11.616 | 1.132 | 0.135 | 0.88 |
| fitted-tree/rf/multiclass | 16 × 3 | 27.484 | 24.288 | 7.416 | 1.650 | 0.096 | 1.04 |
| graph/attachment/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/attachment/binary | 16 × 3 | 945.773 | 801.168 | 231.310 | 10.021 | 0.189 | 1.20 |
| graph/attachment/multiclass | 16 × 3 | 1594.391 | 1239.567 | 388.115 | 104.963 | 0.168 | 1.24 |
| graph/disc/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/disc/binary | 16 × 3 | 1693.961 | 1387.642 | 434.569 | 11.251 | 0.100 | 1.24 |
| graph/disc/multiclass | 16 × 3 | 2913.695 | 2589.149 | 826.041 | 45.568 | 0.173 | 1.10 |
| graph/em/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/em/binary | 16 × 3 | 1504.621 | 1088.615 | 317.211 | 13.738 | 0.109 | 1.39 |
| graph/em/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/gp/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/gp/binary | 16 × 3 | 1043.410 | 733.082 | 221.420 | 42.025 | 0.152 | 1.39 |
| graph/gp/multiclass | 16 × 3 | 2648.713 | 2267.635 | 713.882 | 214.084 | 0.171 | 1.15 |
| graph/lin/regression | 16 × 3 | 2382.357 | 2163.614 | 666.519 | 32.333 | 0.212 | 1.09 |
| graph/lin/binary | 16 × 3 | 597.762 | 427.470 | 131.392 | 4.278 | 0.102 | 1.42 |
| graph/lin/multiclass | 16 × 3 | 1578.414 | 1606.616 | 497.663 | 23.125 | 0.179 | 1.03 |
| graph/mixed/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/mixed/binary | 16 × 3 | 1126.466 | 988.094 | 276.364 | 27.586 | 0.172 | 1.25 |
| graph/mixed/multiclass | 16 × 3 | 2302.502 | 1988.231 | 567.561 | 123.105 | 0.165 | 1.19 |
| graph/mlp/regression | 16 × 3 | 4899.793 | 4289.266 | 1298.682 | 72.789 | 0.162 | 1.15 |
| graph/mlp/binary | 16 × 3 | 1419.185 | 1190.977 | 368.472 | 13.146 | 0.140 | 1.16 |
| graph/mlp/multiclass | 16 × 3 | 3888.561 | 3409.915 | 1010.949 | 56.198 | 0.164 | 1.17 |
| graph/motif/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/motif/binary | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/motif/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/parents-extension/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/parents-extension/binary | 16 × 3 | 2620.866 | 2157.819 | 682.211 | 55.918 | 0.144 | 1.20 |
| graph/parents-extension/multiclass | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/parents-mitra2/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
| graph/parents-mitra2/binary | 16 × 3 | 1837.927 | 1426.397 | 415.478 | 23.339 | 0.147 | 1.30 |
| graph/parents-mitra2/multiclass | 16 × 3 | 3903.678 | 3284.705 | 950.936 | 197.849 | 0.163 | 1.17 |
| graph/parents-tabiclv2/regression | 16 × 3 | REFUSED | REFUSED | — | — | — | — |
