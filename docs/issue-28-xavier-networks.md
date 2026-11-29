# Explicit Xavier network initialization

`NetworkSamplingRequest.weight_laws` accepts `xavier-normal` and
`xavier-uniform`, including mixtures with existing weight laws. These implement
the Xavier affine option in `P2.edge.02`; both variants are exposed because the
[P2 Methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)
name Xavier without identifying its distribution variant. The paper's square
maps are supported; rectangular maps and the seven network architectures extend
that geometry. This does not claim the complete P2 mechanism distribution.

For a matrix with `fan_in` input channels and `fan_out` output channels, the
effective unmasked weights have normal standard deviation
`gain * sqrt(2 / (fan_in + fan_out))`, or uniform bounds
`±gain * sqrt(6 / (fan_in + fan_out))`. These are the standard
[Xavier laws](https://docs.pytorch.org/docs/stable/nn.init.html).
The existing `weight_scale` is the explicit gain. No activation-dependent gain
is inferred. Biases retain their separate Gaussian `bias_scale` control.

Set `fan_in=False` when selecting either Xavier law. Its own fan-in/out scaling
is intrinsic; requesting generic fan-in scaling simultaneously rejects. Named
P1/TabICL mask profiles retain their original Gaussian-only laws and reject a
Xavier substitution. Generic structural masks remain available; their zeroed
entries are not variance-renormalized. Thus a sparse effective matrix is not
claimed to retain the variance of the unmasked Xavier law.

The scale uses each actual matrix shape, including irregular concatenated
parents, experts, gate logits and projected skips. Raw records retain standard
normal or unit-variance uniform draws, while the request and realized multiplier
retain the Xavier law. Full reconstruction checks both. Existing request fields,
defaults and old-law draw order remain unchanged. NumPy RNG custody is retained;
matching Torch RNG bitstreams is not promised.

## Generate and resume

The runnable example draws fresh networks with dense/residual/gated architecture
choices and both Xavier laws, then generates two small CPU datasets:

```sh
r0 generate --config configs/generation/xavier-network-cpu.json --out /tmp/xavier-data
```

Run the same command again to resume. Construction happens inside the guarded
worker for each task; the saved record includes the sampled network and raw
draws. This is a small usage example, not a quota plan proving all architecture
and initialization combinations are represented. For exact coverage, allocate
separate coverage strata to each required combination.

The underlying API is also available in Colab after installing a source revision
containing this change:

```python
import numpy as np
from r0.modules import priors as p

request = p.NetworkSamplingRequest(
    3,
    (5, 3, 1),
    families=("dense",),
    weight_laws=("xavier-normal", "xavier-uniform"),
    fan_in=False,
    weight_scale=1.0,
)
network = p.sample_network(
    request, named_rng=np.random.default_rng(7), raw_rng=np.random.default_rng(19)
)
```

## Verification limits

`test_network_xavier.py` checks every actual affine across seven architectures,
literal NumPy draws/forward calculations across five engines, archive replay,
changed-law rejection and incompatible scaling. Together with existing structural
network and hyperprior tests, **75 cases passed**. The original 25-case rejection
run is retained as RED evidence. Logs and the CLI pilot are gitignored under
`docs/evidence/issue-28-xavier/`.

The CLI pilot saved two tasks with zero failures; repeating it generated zero
new tasks. Complete serialized construction hashes for all seven architectures
and four legacy weight laws matched the earlier `1f87cb4` implementation in all
28 cases. This comparison includes raw records and RNG snapshots, not only
generated values.

These focused results do not replace a full check of the new source. Hosted
Colab, broad campaigns, GPU and downstream predictive effects are not measured.
Gamma-offset category cardinality (`P2.edge.04`) is now available through a
[separate typed graph envelope](issue-28-gamma-cardinality.md).
