# I2 activation option audit

This reconciles all 24 `I2.activation` entries marked `REQUIRED_28` in the finite
inventory. It maps current behavior and evidence; it is not a claim of complete
TabICLv2 prior reproduction or latest-head full-suite acceptance. Implementation
paths below are under `src/r0/modules/priors/lib/` and have public priors exports.

## Primitive operations

| Inventory ID | Current entry point / behavior | Qualification |
| --- | --- | --- |
| I2.activation.01 | `CausalActivation("log_clip_abs")` | Explicit stabilizing epsilon; separate from additive-epsilon `log_abs`. |
| I2.activation.02 | `CausalActivation("log_sigmoid")` | Stable numerical evaluation. |
| I2.activation.03 | `CausalActivation("round")` | Half-to-even rounding retained. |
| I2.activation.04 | `CausalActivation("softmax")` | Across channels within a row, not across task rows. |
| I2.activation.05 | `CausalActivation("tied_max")` | Every tied maximum is marked. |
| I2.activation.06 | `CausalActivation("argmax")` | One-hot first maximum; distinct from tied maximum. |
| I2.activation.07 | `CausalActivation("rank")` | Stable channel-index tie order is an explicit r0 convention. |
| I2.activation.08 | `CausalActivation("argsort")` | Returns ordered channel indices; not inverse ranks. |
| I2.activation.09 | `CausalActivation("relu_power")` | Positive exponent and literal ReLU-before-power behavior. |
| I2.activation.10 | `CausalActivation("signed_power")` | Retains sign with positive absolute power. |
| I2.activation.11 | `CausalActivation("reciprocal_abs_power")` | Positive magnitude descriptor, stabilized absolute base and negative exponent. |
| I2.activation.12 | `CausalActivation("integer_power")` | Exact integer parity and declared exponent bounds. |
| I2.activation.13 | `CausalActivation("interval_0_1")` | Paper interval variant remains distinct. |
| I2.activation.14 | `CausalActivation("interval_abs_le_1")` | Absolute-value interval includes both endpoints. |
| I2.activation.15 | `CausalActivation("sign_positive")` | Zero maps to positive one. |
| I2.activation.16 | `CausalActivation("heaviside_positive")` | Zero maps to one. |
| I2.activation.17 | `CausalActivation("modulo")` | Fractional part handles negative values explicitly. |

`test_causal_activations.py` checks literal scalar values, boundary conventions,
parameterized powers/logs and generated-task serialization. Its channel tests use
explicit expected vectors for softmax, tied maximum, first argmax, rank and argsort
at both input and output placement, including their cross-channel ancestry.
Other checks preserve valid saturation and reject actual nonfinite output without
implicit clipping. These are numerical contracts, not a claim that every Torch
backend gives bitwise-identical tie behavior.

## Selection and calibrated wrappers

| Inventory ID | Current entry point / behavior | Qualification |
| --- | --- | --- |
| I2.activation.18 | `SourceActivationSampler.sample("standard")`, `sample_joint_activation(..., selector="standard")` | Four separate fixed-family slots plus ReLU/signed-power slots. |
| I2.activation.19 | Plain selector in the same APIs | Eight separate fixed slots plus ReLU/signed/reciprocal/integer powers. |
| I2.activation.20 | `calibrate_source_activation`, `fit_joint_activation` | Channelwise frozen input population standardization. |
| I2.activation.21 | Joint standard activation plan's retained `rr_scale` | Shared numerical-preference scope can reuse scale across node/converter operations. |
| I2.activation.22 | Calibrated activation's retained per-channel sampled row indices and shifts | Calibration rows supply shifts; replay never samples task rows. |
| I2.activation.23 | Calibrated activation's frozen output population standardization | Retains output means/scales after the selected primitive. |
| I2.activation.24 | `calibrate_l2_normalization` | One frozen inverse RMS row-norm factor, not independent per-row normalization. |

`source_activation_law.py` preserves duplicate slot identities and the fixed
catalog order. `source_activation_sampling.py` retains categorical/numerical
preferences and decision references, validating all bindings and rollback on
rejected draws. `joint_activation_plans.py` additionally samples standard-wrapper
rescaling in the joint scope. `test_joint_activation_plans.py` checks shared
primitive/scale decisions, JSON binding, and a separate NumPy forward calculation
with known sampled calibration rows.

The joint function, matrix and converter planners call these shared activation
planners. `joint_mlp_realization.py`, `joint_plan_calibration.py` and
`joint_pipeline_realization.py` materialize/reconstruct their frozen wrappers.
Thus older statements that the selector or rescaling has no joint-plan integration
are stale. This does not certify every whole-prior combination or sampling weight.

`test_calibrated_activations.py` verifies that changed task rows do not refit the
wrapper and that large-offset, nearly constant samples retain their spread.
`test_calibrated_transforms.py` checks the L2 factor against an independent 3–4–5
norm example through task generation, decoding and row traces. Standardization
and pipeline tests check placement relative to channel weights and readouts.

## Calibration boundary and remaining qualification

The accepted calibration design freezes independently supplied/reproducible
calibration populations. It deliberately differs from upstream operations that
recompute statistics on each incoming batch. A calibration label alone is not
proof of independence: enclosing construction must retain and validate its
population provenance. Existing actual-population/reference APIs remain separate
from independent calibration. Do not relabel a frozen independently calibrated
operator as literal batch-dependent upstream execution.

Generic activated causal sampling, source-aware joint sampling and explicit
calibration are different entry points with different records. The older generic
activation prior does not silently acquire source selector laws. Numerical scope
sharing, categorical sharing/refresh and frozen replay are explicit controls.

The current focused audit uses primitive, source-selector, joint-plan/function,
calibrated-activation, standardization and calibrated-transform tests. Logs remain
ignored under `docs/evidence/issue-28-i2-activation-audit/`. Other I2 graph, function,
matrix, root, node, category and converter records still require their own audits;
this table does not close those records or the full #28–30 generator scope.
