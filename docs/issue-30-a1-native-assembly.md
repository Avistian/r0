# Named A1 native-frequency component assembly

The existing native-domain path already couples Dirichlet masses to stochastic
softmax emissions. It is separate from the quantile-based `ClassFrequencyRecipe`.
`NativeDomainPrior(frequency_laws=("dirichlet",), emissions=("softmax",))`
normalizes retained Gamma draws into `FrequencyVariableDomain.frequencies`; native
scalar/vector evaluation adds their logarithms to temperature-scaled scores.
There is no missing frequency/softmax primitive to reimplement.

[TabAbax §3.3](https://arxiv.org/html/2611.00562v1#S3.SS3) names Dirichlet frequencies,
softmax/discretization, native cardinality consistency, and no posthoc target warp.
It does not specify the complete coupling, concentration prior, or richer function
catalog. This profile is a named r0 composition of available components, not a
source-equivalent TabAbax generator.

The three configs freeze a sampled four-node Cauchy graph with two logical
variables per node, Gaussian/affine functions, one categorical observed channel
and a regression, binary or three-class target. The remaining channels are latent.
Concentration0.7, temperature1, fixed feature/target references and this narrow
function catalog are explicit authored controls. Root and mechanism parameters
are sampled independently; the configs freeze their realized values. They do not
claim the complete independently sampled richer A1 function-family prior.

```sh
r0 generate --config configs/generation/a1-native-regression.json --out /tmp/a1-regression
r0 generate --config configs/generation/a1-native-binary.json --out /tmp/a1-binary
r0 generate --config configs/generation/a1-native-multiclass.json --out /tmp/a1-multiclass
```

Run `scripts/a1_native_assembly.py --out /tmp/a1-native-proof` through
`scripts/run_check.py python` to reconstruct the finite fixture. The retained
[receipt](examples/a1-native-assembly/report.json) records six actual saved/online
matches, zero-new-task resume, replay of the sampled construction, exact Gamma
normalization and independent NumPy probability/CDF-label equations. Raw Gamma
values, masses, declared widths, parent sets and realized class counts are kept.
The maximum categorical probability difference is below1e-13. Existing
`test_sampled_native.py`, `test_asymmetric_native.py` and the native arithmetic
packet178 provide complementary primitive evidence.

The mass vector is a logit-bias parameter. It is neither a guarantee of finite
class counts nor necessarily the marginal class distribution after nonconstant
scores. Unseen classes and weak tasks remain valid; no empirical rebalancing,
class injection or quality rejection is added. No posthoc target transform is
applied. The original source's final signal filter remains separately qualified.

Earlier full-support typed-topology envelope attempts refused conservative
reservation limits before sampling. The delivered fixture uses supported
fixed-topology `NativeVectorGraphRequest` construction under ordinary limits and
then freezes its runtime recipe. This changes neither admission rules nor any
production algorithm. Frozen configs preserve the realized functions/domains;
construction-law provenance and independent numeric evidence live in the script
and receipt. No fresh-per-task mechanism prior, throughput, hosted feasibility or
foundation-model training claim follows from these six tasks.
