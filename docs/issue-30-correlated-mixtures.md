# Correlated outer preferences

`CorrelatedCoverageMixturePrior` extends campaign-level weight sampling with
shared Gaussian factors. It is an explicit r0 option for #30, not a claim about
a paper's trained mixture or an automatic policy for improving model quality.

Each active component supplies `(key, location, loadings)`. The sampler draws a
single standard-normal vector `z`, shared by the whole campaign, then computes
`logit[key] = location[key] + dot(loadings[key], z)`. Stable softmax gives the
residual component shares. Same-sign factors can favor families together;
opposite signs can favor one against another. Independent factors use separate
columns; zero loadings give fixed logits; low-rank and singular structures are
allowed. The latent covariance is `L @ L.T`. This is **not** the covariance of
normalized probabilities, accepted datasets, or downstream performance.

Keys omitted from `components` receive zero residual mass but retain their
minimum quotas. Active keys must be unique existing stratum names, with finite
locations and equally sized loading vectors of 1–64 factors. At most 4,096
components are accepted. Hierarchical templates are rejected instead of replacing
their branch semantics. Parameter and raw-draw sizes remain bounded.

As with the existing Gamma mixture, minimums are reserved before largest-remainder
allocation. Exact fractions of the sampled binary64 masses avoid arbitrary weight
rounding. Counts are proposed attempts; failures never redraw the preferences or
transfer quota. This is one shared preference draw followed by finite quotas,
**not independent categorical generator selection for each table**. See the
[paper mixture contracts](research/0028-outer-mixture-contracts.md) for that
separate remaining requirement.

## Create, save and run

```python
import numpy as np
from r0.modules import generation as g

# template is a CoveragePlan containing these named strata.
prior = g.CorrelatedCoverageMixturePrior(
    template,
    (
        ("linear", 0.0, (1.0, 0.0)),
        ("polynomial", 0.0, (1.0, 0.5)),
        ("rff", 0.0, (-1.0, 0.5)),
    ),
)
record = g.sample_coverage_mixture(prior, rng=np.random.default_rng(30))
# Persist record.to_json() before executing any shard. Resume that same receipt.
```

The saved eight-task example works with the existing CLI:

```sh
r0 generate-mixture --config configs/generation/correlated-mixture-cpu.json --out correlated-data --shard 0
r0 inspect-mixture --config configs/generation/correlated-mixture-cpu.json --out correlated-data
```

Enumerate all shards with `g.planned_coverage(record.plan)["shards"]`; repeating
one verifies and skips its committed outputs. The receipt binds the original
prior, sampled factors, initial/final RNG states, shifted exponential masses,
normalized shares and exact realized plan. The decoder repeats the draw and
compares the complete receipt. Different preferences remain distinct receipts
even if rounding gives identical counts. Preserve the receipt and all run files
on durable storage when resuming in Colab.

Nonfinite logits or positive-component softmax underflow raise an error without
clipping, retrying or advancing the caller RNG. All five supported NumPy engines
are supported; replay retains the existing same-environment requirement. Legacy
Gamma receipt identities are unchanged in the five-engine comparison packet.

## Verification scope

Literal normal-draw and exact-rational quota oracles cover five engines, shared,
independent, opposing and zero-loading preferences, inactive residual components,
100M planning, malformed controls, underflow rollback, receipt tampering and
saved generation/resume. Existing Gamma and mixture CLI checks are also run.
Ignored raw evidence lives in `docs/evidence/issue-30-correlated-mixtures/`.
These checks do not establish full-branch acceptance, hosted Colab recovery,
100M execution, adaptive difficulty/complementarity signals, or training benefit.
