# Bounded observed-input class probabilities

`priors.explain_generation(task, original_row_indices)` now includes
`observed_class_probabilities` for ordered observations. It reports either
`EXACT_FROZEN_MECHANISM` with class probabilities or `UNAVAILABLE` with a reason.
The requested rows retain their original identities and class vocabulary order.
Existing task/archive probabilities, recipe bytes, targets and training inputs
are unchanged; in particular, column projection still clears task probabilities.

## Conditioning and supported cases

The report evaluates a class law conditional on the **known frozen source
mechanism and retained observation controls**. It is not a Bayesian posterior
integrating over unknown generator parameters, a learned model prediction, or
an assertion that arbitrary stored source probabilities equal `P(Y | observed X)`.
It does not condition on realized context labels. For a requested context row, it
reports the source label-draw law, not a posterior after revealing that label.

The supported observation stages are fixed elementwise affine maps with nonzero
scales and explicit column projections/permutations. Reconstruction uses the
current observed values and frozen affine controls. Privileged original inputs
are used only to refuse a numerically lossy inverse, never to substitute hidden
features into the probability calculation.

- A frozen `LinearRecipe` classification law is supported when every column with
  a nonzero effective class-score coefficient remains observed. Zero separation
  yields the declared constant class-offset law even after active columns vanish.
- A direct `NativeCausalRecipe` stochastic-softmax target is supported when its
  function is frozen linear, its target innovation scale is zero, it has no target
  pipeline, and every continuous parent channel remains directly observable.
  Temperature and frequency-domain log biases follow the declared native law.
  All original observed target descendants are conservatively excluded, even if
  a later projection removes them. Hidden/discrete parents, other target emission
  laws, nonlinear functions and sampled native envelopes remain unavailable.

These are float64 evaluations of the ideal affine law, not quantization-aware
conditional inference. A failed inverse roundtrip (tolerance `1e-12`) or nonfinite
logit is refused. Additionally, the sum of absolute inverse errors multiplied
by absolute target coefficients (including temperature/separation) must bound
each logit error by `1e-12`. This rejects tiny input losses amplified by large
weights; original inputs enter only the refusal bound, not reconstructed logits. Exact status describes the mathematical frozen-mechanism scope;
finite numerical agreement is separately reported in the retained witness.

Masks, imputation, noisy/nonlinear measurements, binning, target transformations
and unsupported source laws return unavailable. This deliberately does not infer
posterior preservation merely because a transformation retains source truth.
Inspection retains its existing admitted source/observation reconstruction; the
new probability calculation itself does not fit a learner or consume randomness.

## Quality-v3 gap remains

Quality retries are **not supported by this report**. Existing public inspection
rejects them with `quality retry inspection requires the retained selected source
record`; this guard is unchanged. The real saved v3 regression test confirms the
refusal even with `signal_check=False` and `require_class_match=False`.

The priors observation validator strips quality metadata because that custody
belongs to the generation request. Reading a declared policy without validating
its selection history would not justify a selected-cohort conditional claim.
Moreover, class-match gates inspect query labels, the OOB signal filter uses all
rows, and regression variation checks both splits. A future exact query-only
quality report needs generation-side selection validation plus a supported source
conditional law; context-only policy flags alone are insufficient. Generic/v3
posterior support therefore remains an explicit implementation/evidence gap.

## Retained finite evidence

Run `python3 scripts/run_check.py python scripts/inspect_observed_class_probabilities.py
--out /tmp/observed-class-laws.json` with the documented shared environment and
single-thread numerical libraries. The driver uses only public generation,
observation, inspection and archive APIs. The retained
[receipt](research/observed-class-probabilities/receipt.json) contains:

- Frozen binary coefficient `-1`, affine inversion and nuisance projection, checked
  against the literal scalar logistic equation.
- Native logits `[0, 2x]`, temperature `2`, frequency weights `[.25, .75]`, checked
  against `3 exp(x) / (1 + 3 exp(x))` in declared class order.
- A float64 affine collapse, correctly reported unavailable.
- A tiny (`1e-16`) native parent whose inverse error is amplified by a `1e16`
  target coefficient, refused despite passing the raw-value roundtrip tolerance.

All four reports survive save/load exactly; task probabilities remain absent.
No training, posterior fitting, downstream benefit or general posterior proof is
claimed. Public tests additionally cover zero-separation multiclass probabilities,
column permutation, active-parent loss, noisy targets, target descendants, lossy
measurements and the actual quality-v3 refusal. Combined-head required checks are
reported in the PR rather than inferred from these finite cases.

The initial absent-report RED and reviewer-proposed amplified-error RED are
retained alongside the receipt. The latter exposed a real defect in a raw-value
`tolerance` check; the final logit error bound fixes it. A limited independent
source review found no further blocker after that correction; it was source
inspection, not an independently executed numerical campaign.
