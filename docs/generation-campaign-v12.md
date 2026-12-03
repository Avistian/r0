# V12: fresh network diversity-selection coverage

`generator-campaign-candidate-v12` preserves all 1,612 V11 source requests and
adds 24 explicitly allocated strata, for 1,636 total. V11 plans and identities
remain unchanged. V12 changes the campaign identity and budget allocation; use
a new output directory/checkpoint. Original cells retain their source request,
weight and floor; their campaign tag identifies V12.

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v12",
    total=100_000_000,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

Planning allocates exactly 100M attempted tasks with the existing lazy quota
planner; it neither iterates over those IDs nor samples their mechanisms. The
new strata have authored r0 weights, not recovered paper mixture probabilities.
This addresses the selector campaign/freshness portion of M30-01 and O30-06.

## Added variety

The 24 cells cross k-means and farthest-point selection, dense and residual
networks, regression/binary/three-class targets, and two shapes. Compact cells
have 32 rows, 16 context rows, two features, Gaussian roots and hidden widths
8/8. Wider noisy cells have 64 rows, 32 context rows, four features, uniform roots,
hidden widths 12/12 and independently sampled post-block innovation scales
from [0.01, 0.1). Both use sampled Xavier normal/uniform weights and existing
activation choices. Every constructor derives the mechanism and selector seed
from the construction/episode/task identities.

Selection uses 32 independent synthetic calibration rows, standardized squared
Euclidean distance, seeded-first-farthest initialization, lowest-index ties,
retained empty-cluster centers and at most 16 k-means iterations. Target and
feature channels are jointly distinct; targets occupy the first selection slots.
These explicit adaptations preserve existing selector semantics and do not fit
calibration on episode query rows. Request bounds are 60 seconds and 32 MiB;
concurrent-memory limits still require a measured pilot.

## Freshness admission and limits

The new no-draw admission recognizes canonical sampled `network` controls and
`network-innovations` wrapping those controls. It validates task/output geometry,
selector budgets, nonzero weight scale and non-erasing mask/activation conditions. Authored
post-block innovation plans require correctly sized stages and positive input
importance; sampled post-block statistics currently require no importance prior
and a nonnegative fixed/uniform/log-uniform/choice scale law. This is conservative
structural qualification, not proof that every realized function is nonconstant
or statistically useful.

Frozen source recipes do not become fresh through new task IDs. Authored-network,
hyperprior, prototype/source-root wrappers, pre-activation innovations, sampled
importance and covariance-root combinations remain outside this new freshness
qualification. They are not newly removed from the underlying APIs; explicitly
fixed/unqualified coverage can still opt out of `require_fresh`. Native-category
channel selection remains unsupported.

The broader V11 portfolio is retained; V12 is not every possible composition of
all architectures, observation policies and source laws. Existing larger shapes
and other families remain in earlier cells. Successful small fixtures and exact
planning do not qualify 100M throughput, downstream quality or Colab durability.
