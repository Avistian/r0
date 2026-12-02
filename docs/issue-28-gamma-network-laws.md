# Authored Gamma network scalar laws

`NetworkGammaPrior(concentration=3.5, scale=0.07)` can be used wherever a
network scalar prior is accepted: `NetworkHyperpriorRequest.depth`, `width`,
`weight_scale` and optional `bias_scale`, and `NetworkInnovationRequest.scale`,
`mean` and optional `importance`. The innovation request now also accepts
`NetworkBetaPrior` for the same fields.

Each realization takes one NumPy unit-scale Gamma draw with the declared positive
shape (`concentration`) and multiplies it by the declared positive `scale`. Python
nearest-integer rounding (ties to even) follows when requested, then the declared
offset. The draw is retained with role `gamma-unit-scale` and its concentration;
the frozen law is retained with the value. `quantile` is null: the Gamma variate
is not a uniform quantile. `low` and `high` are unused and must keep their
defaults; there is no truncation. Nonfinite products fail without retry. A
negative noise scale (possible only through a negative offset) is rejected
without retry. Operational depth/width caps reject rather than clip. The existing
transactions restore every RNG stream if construction fails.

```python
from r0.modules import priors as p

profile = p.NetworkHyperpriorRequest(
    p.NetworkSamplingRequest(2, (1,), families=("dense",)),
    depth=p.NetworkScalarPrior("fixed", 2, 2),
    width=p.NetworkScalarPrior("fixed", 3, 3),
    weight_scale=p.NetworkGammaPrior(concentration=3.5, scale=0.07),
)
noise = p.NetworkInnovationRequest(
    p.NetworkGammaPrior(concentration=1.8, scale=0.05), scale_scope="per-channel"
)
```

The separate `network-gamma-prior-v1` record leaves existing scalar and Beta
records and random-draw paths unchanged. Hyperprior and innovation decoding pick
the record class from its version, so saved recipes, strict decoding and
complete construction replay use the existing network archive machinery.
Changing a shape or scale changes the request identity; do not reuse an old run
directory for a changed profile.

This is an authored capability. It does not identify a selected paper or
pinned-source configuration, and it does not treat searched hyperparameter
settings as a final model configuration. The shape/scale parameterization and
round-before-offset order are explicit r0 semantics; they have not yet been
reconciled line by line with the pinned PFN source.
