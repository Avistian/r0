# Authored Beta network scalar laws

`NetworkBetaPrior(alpha=1.1, beta=2.0, low=2, high=5, rounded=True)`
can be used for `NetworkHyperpriorRequest.depth`, `width`, `weight_scale`
and optional `bias_scale`. Width can use the existing shared or per-hidden-block
lifecycle. Depth still follows the request's explicit depth semantics.

Two independent unit-scale Gamma draws with the declared positive shapes produce
`u = a / (a + b)`. The value is `(1-u)*low + u*high`, followed by Python
nearest-integer rounding (ties to even) when requested, then the declared offset.
Both Gamma draws and the frozen law are retained. `quantile` is null: the Beta
variate is not a uniform quantile. Zero-total or nonfinite Gamma arithmetic fails
without retry; operational dimension limits reject rather than clip. The existing
transaction restores all three RNG streams if construction fails.

```python
from r0.modules import priors as p

profile = p.NetworkHyperpriorRequest(
    p.NetworkSamplingRequest(2, (1,), families=("dense",)),
    depth=p.NetworkBetaPrior(alpha=1.1, beta=2, low=2, high=5, rounded=True),
    width=p.NetworkBetaPrior(alpha=2, beta=4, low=3, high=8, rounded=True),
    weight_scale=p.NetworkScalarPrior("fixed", 0.1, 0.1),
    max_hidden_blocks=5,
    max_hidden_width=8,
)
```

The separate `network-beta-prior-v1` record leaves existing scalar records and
random-draw paths unchanged. Full recipe serialization, strict decoding and
replay use the same network archive machinery. Changing shapes changes the
request identity; do not reuse an old run directory for a changed profile.
Large-sample law contracts for these shapes live in `docs/contracts/`.

[Original PFN v1 Table 5](https://arxiv.org/html/2112.10510v1) lists scaled Beta
width/depth alternatives and unscaled Beta dropout alternatives in a searched
hyperparameter grid. This supplies authored scalar capabilities relevant to
`PFN.function.05–06`; it does not identify the selected paper configuration or
reproduce a full paper prior. The increasing-endpoint affine convention and
ties-to-even rounding above remain explicit r0 semantics. The separate
[source integer-bin law](issue-28-pfn-beta-integer.md) implements the pinned
helper without changing these records. Configurable authored Beta dropout is
covered by [its own profile](issue-28-authored-beta-dropout.md); original PFN parameter
initialization remains separate. No mixture over grid entries is inferred.
