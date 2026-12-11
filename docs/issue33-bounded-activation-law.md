# Explicit bounded activation production law

`GeometryGraphRequest(version="geometry-graph-bounded-activations-v1")` selects a
new construction law for base geometry graphs. The original
`geometry-graph-request-v1` remains the default, with unchanged descriptors and
random decisions. This is a distribution change, not a numerically equivalent
optimization or a repair to the original independent-calibration contract.

The new law retains the original named selector/exponent draws and deterministically
maps `exp`, `square`, and positive `power`, `integer_power`, `relu_power`, and
`signed_power` into `bounded_<kind>_v1` primitives. Each descriptor explicitly
contains `bound=1000000`; powers also retain their exponent. Other primitives
are unchanged. Every activation plan carries
`joint-activation-plan-bounded-v1`, including unchanged primitive selections, so
reconstruction can validate the mapping against its original decision ledger.

For finite inputs, the new primitive evaluates the corresponding mathematical
function with its output magnitude saturated at one million. Odd integer powers
and signed powers retain their signs; fractional ordinary powers still reject
negative inputs. Bounded powers require positive exponents. Exponential inputs
are capped at `log(bound)` before exponentiation. Squares cap absolute inputs at
`sqrt(bound)` before squaring. Other powers calculate the saturated magnitude in
log space using float64 intermediate arithmetic before returning the input dtype.
Saturated endpoints are exactly the declared bound. These formulas avoid first
computing an overflowing primitive and then masking it.

Independent calibration fits the **new bounded primitive**, then freezes its
input/output statistics as before. The bound applies to the primitive output,
not the subsequently standardized activation, graph node, target, or entire
model. Linear/product stages, other primitives and resource limits can still fail;
this profile is not a guarantee of success for every possible recipe.

The policy is scoped only while sampling a graph's construction plan. Evaluation
uses the stored descriptor and never consults ambient policy. I2 replanning uses
the stored geometry version as well. Request fingerprints, plans and archived
recipes distinguish the new law. No failed seed is retried or replaced, and no
family is removed. Parent/pipeline geometry profiles remain separately scoped.

Author checks cover float32/float64 extremes, finite bounds, Decimal exponential
oracles, fractional-power domain errors, large integer parity, signed zero,
calibration ordering, ledger tampering and serialized plan reconstruction.
Existing activation and MLP tests continue to exercise the original law.
Production candidate measurements and full-suite results are separate evidence;
these unit checks alone do not qualify an A100 workload or establish disk sizing.

The production catalog selector `bounded-activations-v1` also declares a 16 GiB
per-producer I2 construction allowance for combined retained-record and runtime
accounting. The original profile retains 8 GiB; raw-draw limits and the aggregate
estimator are unchanged. This allowance must fit the actual host allocation for
every concurrent producer. It is not a measured RSS claim or a storage allowance.
