# Kumo posthoc target recomputation

K1.boundary.08 is now an executable ordered observation stage:
`KumoRelabelObservationStage(KumoRelabelPlan(...))`. It consumes the current visible
features after preceding transformations, and runs before missingness. Kumo
[Appendix A.4](https://arxiv.org/html/2611.23001v1#A4) specifies a 10% table gate,
1–4 input features, linear/MLP/GP functions, randomly sized classification groups,
and optional rank perturbations; these augmentations begin at stage2.

The paper does not disclose all family-selection or parameter laws. The public
plan therefore names its **authored r0 priors** explicitly. It does not claim that
these defaults are recovered private Kumo settings or complete checkpoint fidelity.

## Explicit computation

The default gate is0.1 and training stage2. A feature count is uniform over
1..min(max_features,current_width), then a uniform permutation selects columns.
Family weights are explicit (default1:1:1). Linear weights and two-layer tanh-MLP
weights are independent Gaussian draws scaled by inverse square-root fan-in;
weight/bias scales and hidden width are public. The GP is an exact finite-population
Gaussian draw with an authored RBF covariance plus a declared positive diagonal
nugget. It is not a Fourier approximation. The row/workspace caps reject a selected
GP that cannot fit; no cheaper family, clipping, retry or jitter repair replaces it.

Regression uses the recomputed scalar score. Classification uses empirical
midranks (tied scores remain tied), Dirichlet masses and frozen quantile thresholds.
Optional uniform rank jitter has bounded magnitude, so only rows within that
rank distance of a boundary can change classes. Missing classes are retained.
The current target posterior is cleared: realized labels are not posterior
probabilities. Original targets/posteriors remain in privileged observation truth;
original source scores retain their original provenance, while new scores are
recorded in the stage receipt. No model is fitted to real or synthetic labels.

A following target-dependent mask uses the recomputed labels, and its retained
privileged driver is checked during replay. Sequences without this stage preserve
their original-target driver semantics. Archives replay raw draws and deterministic
equations; there is no learned mechanism to refit. Exact GP draws depend on the
whole finite input population; row-prefix/pathwise invariance is not claimed.

## Runnable saved and online example

```sh
r0 generate --config configs/generation/kumo-relabel-cpu.json --out /tmp/kumo-relabel
```

This freezes20 candidate IDs before execution and retains the actual0.1 gate.
The same `RunRequest` works with `OnlineDatasetStream`. The focused test forces a
positive MLP control and compares online/archive bytes, then checks saved resume;
training acknowledgements remain0. The CLI completed20/20 in0.20s with no failures.

[Receipt](research/kumo-relabel/receipt.json) retains the default-policy activated
IDs, configuration/archive hashes and independent forced-family controls. Each
control includes current selected inputs, raw function draws and scores. The
linear and scalar-loop tanh-MLP equations agree to0 and2.22e-16 respectively. The
first-two-row GP marginal is checked against its closed-form two-variable
Cholesky expression, error2.22e-16. This is a bounded numerical witness, not an
audit of every permitted hyperparameter or downstream usefulness proof.

Ten new focused cases plus17 existing ordered-observation cases pass. Checks cover
transformation order, class-boundary jitter, tied-score preservation, inactive
stage/gate, posterior clearing/original posterior retention, new mask-driver
semantics, GP admission rollback, nonfinite refusal, receipt mutation and
saved/online/resume. An independent source review caught the initial one-hot
posterior mistake; it was corrected before publication and the focused cases rerun.
