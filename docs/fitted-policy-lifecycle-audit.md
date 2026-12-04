# Fitted-source policy coverage

This audit separates frozen fitted equations from population-refitting sources.
A numerical parameter edit of an exported tree is not a new fit.

## Already implemented: independent frozen fits

Public `sample_fitted_graph` retains independent fit inputs, targets, backend
receipts and exported functions in `FittedFunctionalCausalRecipe.fits`.
`sample_parameterized_fitted_graph` additionally retains each node's
`parameter_samples`, including its prior, actual plan and RNG custody.
`TypedInterventionPolicyRequest(base=source, ...)` and
`sample_typed_intervention_policy` keep the complete source in both the request
and realized intervention's base. Metadata-only authored views are validation
previews; they never replace the retained source in the policy receipt.

Implementation: `priors/lib/fitted_graph.py`, `sampled_fitted_graph.py`,
`typed_policy_request.py`, `typed_policy_sampling.py` and `typed_policy_output.py`.

Existing public evidence:

- `tests/priors/test_typed_intervention_policy.py::test_fixed_fitted_envelope_retains_original_fit_without_backend_refit`
  verifies actual independent fitting, retained fit custody, hard policy output
  and replay while forbidding another sklearn backend fit.
- `tests/explorer/test_typed_policy_envelopes.py::test_retained_envelopes_through_guarded_policy_worker`
  covers fitted structural trees and sampled fitted parameters, both independent
  reference and source-reference bounds, full source archives, saved comparisons,
  original-row traces and reopening. The source remains active.
- `tests/priors/test_typed_policy_outer_admission.py::test_sampling_fitted_base_checks_aggregate_before_fit_custody_replay`
  checks refusal before source snapshot replay and unchanged caller streams.

## Qualified here: independent sampled XGBoost fits

Public `sample_parameterized_xgboost_graph` produces `SampledXGBoostGraph` with
actual independent fit tables/model export and the depth/count parameter samples.
It already works as the complete `base` of a typed policy; no additional wrapper
or source unwrapping is needed. The source fits and original parameter samples
remain byte-for-byte represented in saved policy JSON.

The missing explicit `sampled-xgboost-functional-causal-v1` preview case caused an
invalid policy's metadata check to restore the fitted source RNG before rejecting
its invalid label declaration. The preview/planner now explicitly treat this as a
frozen fitted graph. Actual source decoding and strict custody checks still run
after metadata admission.

`tests/priors/test_sampled_xgboost_policy.py` uses a fitted structural equation
in place of an authored `1000*x` placeholder. Source-reference bounds match the
actual fitted outputs. A soft `initial` parameter law changes the separately
realized exported function while the original fits and parameter samples stay
unchanged. Backend training is forbidden after construction. Saved pair replay,
original-row inspection, altered parameter-draw refusal, early metadata rejection
and caller RNG rollback are covered. This is exported-parameter perturbation,
not fitting on modified support rows or evidence of training benefit.

Independent policy references use the existing typed keyed reference stream;
source references use the declared complete source row identity. Matched/fresh
comparison semantics and target transformations remain the existing typed policy
contract. No new population-refit or fixed-calibration wrapper is implied.

## Frozen batch-reference and mixed-independent fits

`fit_population_graph` and `sample_parameterized_population_graph` produce an
explicit `explicit-population-freeze-r0-v1` source. The `batch-refit-reference`
name records how the original fit was constructed: policies do not refit that
population. `mixed-independent` likewise keeps its original sampled fit table.
These two frozen modes now use the existing typed policy interface directly,
retaining all fits, prefix digests, fit identities and optional parameter samples.
Source-reference and independent-reference laws use the existing functional
keyed streams. New query identities evaluate the same frozen fitted equations.

`tests/priors/test_frozen_population_policy.py` covers both modes, sampled and
explicit plans, hard actual fitted extrema and soft exported tree-value edits.
Saved pairs and original-row traces replay with backend fitting forbidden. A new
query retains the full original source and fit identity; altered fit inputs
refuse. This preserves construction custody rather than treating an edited
export as another backend fit.

## Still separate

`support-population-functional-causal-v1` and both fitted versions when their
`population` is `support-only` refuse before any fit snapshot is restored.
Support generation partitions the declared split and uses separate
`fit-population-v1/support` and `fit-population-v1/query` streams. The current
ordinary typed reference does not implement that contract. A source-aware
reference/capture path is required before admitting these sources.

Actual `BatchGraphRecipe` fit-and-emit passes, population XGBoost and automatic
refitting on new support/query populations remain separate. This frozen-policy
extension does not establish those lifecycles. Row-owned recursive forest
policies have their separate source-aware adapter and evidence in
[sampled row population policies](https://github.com/Avistian/r0/pull/308).
