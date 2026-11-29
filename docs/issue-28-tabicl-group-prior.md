# TabICL group and subgroup controls

`sample_tabicl_group_prior(group_id, rng=...)` retains one group's hyperlaws.
`sample_tabicl_subgroup(group, subgroup_id, rng=...)` samples values from those
same laws. Both are public priors APIs, with strict JSON decoders and raw draws,
initial/final snapshots, atomic failure handling and exact construction replay.

The [pinned configuration](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_prior_config.py#L18-L73)
and [sampler](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_hp_sampling.py#L103-L205)
define these lifetimes:

| Control | Retained per group | Drawn per subgroup |
| --- | --- | --- |
| Activation factory | Logits `[1,U(-5,6),...]` | Same factory; layer types are drawn when constructing each table |
| Ordinary switches | Logits `[1,U(-3,5),...]` and selected value | Same selected value |
| Causes, layers, width, initialization/noise scale | Truncated-normal mean and relative standard deviation | One scalar realization per control |
| Dropout | Two shape parameters in `[0.1,5]` | `0.9 × Beta(a,b)` |
| Model family | Fixed probabilities 0.7/0.3 | One MLP/tree choice |

Ordinary switches cover class conversion type, block dropout, effect target,
clique, feature sorting, root sampling method and both presampling flags.
`is_causal=False` is the pinned fixed default; `True` explicitly requests the
additional causal mode. Optional activation controls retain the already named
catalog/Fourier extensions.

The [dataset call chain](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_dataset.py#L504-L741)
places the family choice at subgroup scope. Reusing a subgroup means reusing
that choice, dropout and scalar settings. Resampling them independently for
each layer or table would change the hierarchical law.

This implementation uses explicit NumPy streams, float32 softmax probabilities
promoted for categorical sampling, inverse-CDF truncated normals and a gamma
ratio for Beta. It does not claim upstream Python/Torch/SciPy bit identity or
identical random consumption order. Zero/invalid numerical draws reject without
clipping or retries. Scalar support is not clipped to future architecture caps.

Group and subgroup IDs are caller-owned labels. This API does not yet map
original task IDs to groups, enforce group size, or construct the resulting MLP
or tree. A fresh-dispatch constructor must retain these records with each table
and bind its architecture to the recorded values. Those integration requirements
remain open; these records alone do not close the 70/30 generator profile.
