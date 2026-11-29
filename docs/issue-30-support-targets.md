# Support-fitted regression target normalization

[O’Prior §2.2, equation 7](https://arxiv.org/html/2605.18971v1#S2.SS2) describes
regression-target normalization from support labels (`OP.observation.30`).
`SupportTargetTransformPlan` adds this fitted operation separately from existing
unfitted `TargetTransformPlan` maps. Query labels never determine the location,
scale, or optional clipping bounds.

The r0 numerical convention is population standard deviation (`ddof=0`) with a
positive explicit floor (`1e-8` by default). For support mean m and scale
`max(std, scale_floor)`, observed labels become `(y-m)/scale`. Optional
`clip_sigma` clips raw labels to support-derived bounds before normalization.
Constant support remains valid; the receipt reports its zero unfloored deviation
and the effective floor. Nonfinite results fail without implicit clipping/retries.

A plan may include one unfitted `post=TargetTransformPlan(...)` for deterministic
maps after normalization. Nesting another fitted normalization is rejected.
Declared `source_units` refer to the original labels; a post-map may declare its
input as support-standardized units and name its final units. Any separately
configured `TargetNoisePlan` runs last, in the transformed units. Noise after a
bounded post-map can produce labels beyond that map's range.

```python
import torch
from r0.modules import priors as p

plan = p.SupportTargetTransformPlan()
labels, fit = p.apply_support_target_transform(
    plan,
    torch.tensor([1.0, 9.0, 5.0, -3.0], dtype=torch.float64),
    torch.tensor([0, 2]),
    task_type="regression",
)
assert labels.tolist() == [-1.0, 3.0, 1.0, -3.0]
assert fit["calibration_rows"] == [0, 2]
```

Set `ObservationRequest(..., target_transform=plan)` to retain the fit with saved
tasks. The original regression targets stay in privileged observation truth;
restoration recovers them exactly. The target-transform receipt binds plan,
original targets, support row indices and fitted moments/digest. Validation
recomputes support calibration before post-maps/noise and rejects altered labels
or fit records. Existing unfitted plans keep their prior serialization and behavior.
This option never normalizes category codes.

```sh
r0 generate --config configs/generation/support-targets-cpu.json --out normalized-targets
r0 generate --config configs/generation/support-targets-cpu.json --out normalized-targets
```

The example combines support normalization, a tanh post-map, Gaussian target
noise, feature preprocessing and explicit imputation. The second invocation
resumes completed IDs. Classification target mappings, target censoring/mixtures,
sampled normalization hyperpriors and production coverage remain distinct work.
