# Additive regression target mixtures

[O’Prior §2.2](https://arxiv.org/html/2605.18971v1#S2.SS2) names target mixture
perturbations after support normalization (`OP.observation.33`), but does not
specify their component families or parameter law. `TargetMixtureNoisePlan`
provides an explicit r0 implementation and additional family choices; it is not
an exact reconstruction of an undisclosed upstream prior.

For every row, select component k with its declared weight and emit
`observed_y = transformed_y + location[k] + scale[k] * innovation`.
Components may be Gaussian, Laplace, Student-t (positive df), or point masses.
Point masses require scale zero and draw no innovation; other families draw even
at zero scale. A zero-location point component permits an unchanged subpopulation.
No centering is implicit: nonzero locations change the conditional mean where
that mean exists. Student-t df at or below two does not have finite variance;
at or below one it does not have a finite mean. Finite realized draws do not
establish finite population moments. For Laplace and Student-t, scale is the
family's scale parameter, not its standard deviation.

Weights are nonnegative, including explicit zero-weight components, and must sum
to one within 1e-12 absolute floating-point tolerance. Sampling divides by their
accurately summed total to absorb this admitted roundoff only. The original
weights remain in the plan. There is no repair of arbitrary weights. Plans have
1..128 ordered components, finite locations/nonnegative scales and bounded
workspace/parameter admission. This is a regression-only observation layer;
it does not reinterpret class codes as numerical targets.

One categorical uniform per row is drawn first. Then selected innovations are
drawn in component order and original row order. The receipt records uniforms,
component assignments/counts, innovations, initial/final generator states and a
binding to the complete plan and original values. Zero-weight components remain
visible in counts but never produce a row. Nonfinite output rejects the entire
operation with RNG rollback; no clipping, retry or task filtering is implicit.

```python
import numpy as np
from r0.modules import priors as p

plan = p.TargetMixtureNoisePlan(
    (
        p.TargetNoiseComponent(weight=0.8, scale=0.1),
        p.TargetNoiseComponent(weight=0.15, location=2.0, scale=0.5, family="student-t", df=2.0),
        p.TargetNoiseComponent(weight=0.05, scale=0.0, family="point"),
    )
)
values, probabilities, receipt = p.draw_target_noise(
    plan,
    np.zeros(20),
    classes=0,
    probabilities=None,
    rng=np.random.default_rng(17),
)
assert probabilities is None
assert sum(receipt["draws"]["component_counts"]) == len(values)
assert len(receipt["draws"]["uniforms"]) == len(values)
```

Use `ObservationRequest(..., target_noise=plan)` to compose with support-only
normalization, deterministic target maps, feature preprocessing and imputation.
Noise runs after target normalization/post-maps in their resulting units and can
leave a bounded post-map's range. Original targets remain privileged and
restorable. Archive validation reconstructs every draw and output; request-bound
resume rejects changed plans. Existing `TargetNoisePlan` JSON/streams/receipts
are unchanged.

```sh
r0 generate --config configs/generation/target-mixture-cpu.json --out mixture-data
r0 generate --config configs/generation/target-mixture-cpu.json --out mixture-data
```

The example combines all four families with normalized/tanh-mapped targets,
feature missingness and imputation. The second invocation resumes existing IDs.
This implements explicitly configured row mixtures, not covariate-dependent
mixture weights, sampled hyperpriors, shared subgroup effects, survival censoring,
or a production-qualified distribution. Those remain separate generator work.
