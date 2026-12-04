# Finite support maps and ordinal observation compositions

Three named compositions exercise existing public observation primitives for
OP.observation.04,17,18. The primary [O-prior description](https://arxiv.org/html/2605.18971v1#S2.SS2)
permits skew correction and uniform/quantile ordinal bins. Its unspecified exact
choices are not inferred here. These are explicit r0 adaptations:

| Profile | Ordered construction | Fixed choices |
| --- | --- | --- |
| Skew-to-normal | Exponential feature → context-fitted empirical normal map | Midpoint knot probabilities, interpolated CDF, recorded finite tail clipping |
| Uniform ordinal | Exponential feature → context mean/std scaling and clipping → equal-width ordinal cuts | Clip to[-2,2], cuts[-1,0,1], four declared levels |
| Quantile ordinal | Exponential feature → context-fitted empirical uniform map → equal probability cuts | Cuts[.25,.5,.75], four declared levels |

Only context feature rows fit statistics. Targets are unchanged; neither context
nor query targets select transformations. Exact cut ties go to the upper bucket,
tails saturate and absent ordinal levels retain their declared vocabulary.
Uniform bins mean equal widths in the explicitly standardized/clipped feature
coordinate, not a guarantee of uniform category frequencies. Quantile bins also
do not guarantee exactly equal occupancy with ties or a small finite sample.

```sh
python3 scripts/run_check.py python scripts/op_support_maps_walkthrough.py \
  --out /tmp/op-support-maps-new
```

The script emits the three public request JSONs and six real task archives.
The [retained report](examples/op-support-maps/report.json) records independent
NumPy interpolation/scalar NormalDist inverse-CDF oracles, query-only perturbation
with identical retained support fits, unchanged targets, exact saved/online
identity and validated archive replay. Resume attempts zero new tasks. Source
restoration retains original features for audit.

This packet verifies bounded equations and public composition. It does not claim
to recover the source skew-correction selection law, bin-count distribution,
transform probabilities or full O-prior profile. No learner or training run is
used; scientific usefulness and source algorithm equivalence remain unmeasured.
