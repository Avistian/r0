# TabICL input-law profiles

`SourceRootProfile` accepts `tabicl-code-normal`, `tabicl-code-uniform` and
`tabicl-code-mixed`. These names retain a distinct `tabicl-9530bd6-law-selection`
source identity. Existing P1/P2 profiles retain their original laws and replay.

The [pinned XSampler](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_utils.py#L43-L121)
presamples Gaussian means and multiplicative scale factors when requested,
including unused statistics under uniform sampling. Mixed sampling draws three
thresholds in [0,0.66), then conditional Gaussian, categorical and Zipf tests,
with uniform as the remaining branch. Categories range from 2 through 20, with
random normalized probabilities. Zipf exponents range from 2 through 4 and
values are clipped at 10. Required source normalization is sample
standardization for categorical columns and population centering for Zipf.

The profile sampler freezes one selection and retains both RNG snapshots, raw
conditional draws and unused model statistics. Sampling and decoding enforce
profile-specific category bounds before replay. Gaussian, uniform and clipped
Zipf laws use existing admitted emitters; category bounds do not change P1.
This implementation uses explicit NumPy streams and float64 arithmetic, without
claiming upstream Python/Torch/NumPy bit identity.

The lifecycle remains explicitly `frozen-selection-r0-v1`. Reusing the frozen
law does not redraw mixed choices. `source_normalization` describes required
operations; it does not silently normalize generated values. Use
`draw_source_root_batch_reference` with `standardize`, `center` and `identity`
for an actual emitted population, or the separately named independent
calibration API for frozen transforms. Degenerate category standard deviations
reject without epsilon or retries. The [retained MLP population wrapper](issue-28-tabicl-population-network.md)
now binds one selected root profile and emitted table to activation calibration.
Full group/subgroup and fresh source-architecture construction remain pending.

Focused checks cover five-engine conditional-law oracles, all mixed branches,
category endpoints, retained unused statistics, exact raw replay, batch
normalization and generated graph JSON/ZIP replay. The initial decoder rejection
for categories above 10 is retained in ignored evidence alongside its fix.
These component checks do not establish full source-prior or 100M readiness.
