# Sampled policies on retained row-owned forests

`priors.sample_population_intervention_policy(source, request, selection_rng=...,
value_rng=..., calibration_rng=...)` uses a public
`TypedInterventionPolicyRequest` to select explicit surgery on a retained
`RecursivePopulationGraph`, `CalibratedPopulationGraph`, or
`CalibratedPopulationQuery`.

This is a row-owned population adapter. It does not unwrap the source into a
plain authored graph: that graph contains placeholders at population nodes.
Numerical bounds come from the actual replayed node state/readout/native-value
stages, including each original row's retained forest. Categorical locations
use the typed request's explicit vocabulary probabilities; no claim of empirical
source frequencies is made.

For hard policies, set `bounds_lifecycle="source-reference-population"` and match
`reference_rows`, `reference_seed`, and `reference_task_id` to the complete current
source population. Independent reference construction is explicitly unsupported
in this slice. Target calibration remains the original independent fit; source
bounds are not a new calibration or a fit on query labels.

`mode="matched"` retains every original row-forest receipt. `mode="population"`
uses the existing explicit population intervention constructor and its keyed
population identifier to realize the intervention forests. Bounds still describe
the retained source population. Both preserve original row and split identity.
Calibrated/query wrappers retain the entire source lineage and fixed calibration.
For a `CalibratedPopulationQuery`, `source.original` is its actual retained query
population; bounds and generation identities use that population, not an earlier
ancestor or the independent calibration population.

Soft parameter laws may address ordinary authored nodes. Laws on population
replacement nodes are rejected: their stored functions are placeholders, and
editing them is neither a forest parameter edit nor refitting. This adapter does
not export, edit, or refit hidden fitted models. There is no automatic retry.

The `SampledPopulationPolicy` archive retains the complete source, typed request,
selected nodes, bounds, source fingerprint, realized intervention, all initial
and final policy streams, and raw policy draws. It is a contextual receipt;
serialize the whole wrapper, not just its authored change. `recipe_from_dict`
replays the complete source-bound policy and rejects changed bounds/receipts.
`generate_task` requires the original seed/task identity and CPU execution.
`generation.RunRequest` and saved group loading use the ordinary generation path.

Caller RNGs are published only after the complete policy/runtime succeeds.
Conservative source custody and request admission precede source replay and policy
sampling. Final complete-envelope admission may reject after private staged draws;
that rejection still leaves caller streams unchanged.

Focused verification includes an adversarial placeholder `1000*x` versus actual
row-owned leaves near 5: bounds match the latter on functional, native, native
vector and converted numeric graphs. Saved generation/reopening, bound tampering,
fixed calibration/query lineage, fresh population receipts, and RNG rollback are
checked separately. Categorical-address behavior uses existing typed clamp
primitives; this initial fixture matrix qualifies numeric addresses.

## Remaining separate lifecycles

Independent-fit, support-fit and batch-mean forest wrappers are not admitted by
this adapter. Neither are sampled/population XGBoost envelopes: their fitted model,
training-row ownership and sampling provenance need a separate lifecycle adapter.
Plain causal, GP-root, observation, environment-mixture, and already-intervened
sources are also rejected. Existing explicit APIs for other sources remain
separate. No explorer UI, nested policy chain, GPU or downstream training-benefit
claim is made here.
