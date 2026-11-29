# Shared latent confounding in regression observations

[O’Prior §2.3, equation 8](https://arxiv.org/html/2605.18971v1#S2.SS3)
adds a support-normalized latent factor to selected features and targets
(`OP.observation.46`). `LatentConfoundingPlan` implements this joint observation
operation. Its explicit latent families, loading matrices and multi-factor
extension are r0 choices, not claims about undisclosed upstream distributions.

Draw independent latent values for every row/factor, then normalize each factor
using only its support mean and population standard deviation (`ddof=0`). A
positive `scale_floor` (default 1e-8) makes constant or one-row support explicit:
its unfloored deviation and effective scale are retained. Such a factor does not
have unit support variance when the floor is active. No retry or rejection of a
low-variance support sample is implicit.

For normalized factors Z, feature loadings B (factors × selected columns) and
target loadings c, the observations are:

- `X[:, columns] += (Z @ B) * feature_scales`
- `y += (Z @ c) * target_scale`

With `relative_to_support=True`, the scales are the floored population standard
deviations of the selected feature values and target values at this stage,
computed on support rows only. With `False`, every scale is one and the loadings
are in the current feature/target units. Loadings may be positive, negative or
zero. Zero loadings still consume and retain latent draws. Unselected features
are unchanged. The latent factors are privileged evidence, not new predictor
columns or a direct causal edge from an observed feature to the target.

Plans support 1..16 independent latent factors and 1..256 unique selected columns.
Gaussian, Laplace and Student-t raw factor laws are available. Student-t df must
be positive; its raw population variance is undefined for df <= 2 and its mean
is undefined for df <= 1. Finite sample normalization does not establish those
population moments. Independent draws do not imply orthogonal realized factors
or a prescribed Pearson correlation among final observations.

```python
import numpy as np
import torch
from r0.modules import priors as p

plan = p.LatentConfoundingPlan(
    columns=(0, 1),
    feature_loadings=((0.3, -0.2), (0.1, 0.4)),
    target_loadings=(0.5, -0.2),
    relative_to_support=False,
)
inputs = torch.zeros((8, 2), dtype=torch.float64)
targets = torch.zeros(8, dtype=torch.float64)
x, y, receipt = p.apply_latent_confounding(
    plan,
    inputs,
    targets,
    torch.tensor([0, 1, 2, 3]),
    rng=np.random.default_rng(17),
    task_type="regression",
)
assert x.shape == inputs.shape and y.shape == targets.shape
assert len(receipt["raw_latent"]) == 8
assert len(receipt["latent_fits"]) == 2
```

Use `ObservationRequest(..., confounding=plan)` for API/CLI generation. The joint
operation runs after feature moments/quantiles/measurements and target
normalization/post-maps/noise, before query shifts, typed encodings, masking and
imputation. Consequently confounding can move bounded target maps outside their
range, and it can affect feature-driven missingness probabilities. Target-driven
masking continues to use original source targets. Existing target-noise and mask
RNG streams are unchanged; confounding has a separate stream keyed by observation
seed, source seed and task ID. All columns/targets must be complete finite CPU
float64 buffers at this stage.

The v10 observation receipt retains the full plan, support rows, raw factor draws,
factor fits, effect scales, initial/final RNG snapshots, original target origin
and a binding to input features/targets. Replay recomputes the joint operation
and validates its entire receipt before checking saved targets, encoded values
and masks. Original features and targets remain exactly restorable from privileged
truth. A late nonfinite result rolls back the supplied RNG without mutating input
buffers. Workspace and parameter limits apply before factor draws.

```sh
r0 generate --config configs/generation/latent-confounding-cpu.json --out confounded-data
r0 generate --config configs/generation/latent-confounding-cpu.json --out confounded-data
```

The example combines two factors, support-scaled effects, query shifts,
measurement noise, imputation and transformed/mixture-perturbed targets. Its second
invocation resumes completed IDs. Existing configurations without confounding
keep their earlier observation formats and campaign identities.

This numeric-target operator accepts regression only. Applying confounding to
classification latent scores/probabilities, sampled loading/dependency priors,
subgroup effects, support shortcuts and complete joint diversity/resource
qualification remain separate work. This is not a measured downstream robustness
claim or a completed production campaign distribution.
