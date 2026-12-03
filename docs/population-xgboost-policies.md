# Sampled policies over retained population XGBoost fits

`priors.sample_population_xgboost_policy(source, request, selection_rng=...,
value_rng=..., calibration_rng=...)` preserves the complete population XGBoost
source and delegates policy selection to the existing typed policy sampler.
`request` is a `TypedInterventionPolicyRequest` whose `base` must equal
`source.runtime`, including every realized fitted function. Supplying the
original authored placeholder graph is refused.

The returned `SampledPopulationXGBoostPolicy` retains `source` and `policy`.
It works with `generate_task`, `recipe_from_dict`, `generation.RunRequest`,
saved generation, `generate_population_xgboost_policy_pair`, saved causal pairs,
and `explain_generation`. Fitting tables in inspection remain separately
labelled fit-population tables; their row IDs are not query row IDs.

## Supported lifecycle

Functional, native scalar, native vector and converted runtime graphs use the
same typed hard locations and soft parameter laws as ordinary typed policies.
Both explicit and parameter-sampled population XGBoost sources retain their
original fits, actual-parent input tables, synthetic targets, prefix digests,
fit row IDs and parameter-sampling receipts.

For hard policies, use `bounds_lifecycle="source-reference-population"` and the
complete source row count. The declared reference identity must be a valid
query of this exact source:

| Original population | Reference and generation identity |
| --- | --- |
| `support-only` | Original fit seed/task, one retained episode |
| `batch-refit-reference` | Original fit seed/task, one retained episode |
| `independent-ancestors` | Query seed/task distinct from fitting identity |

These are the existing population XGBoost contracts. Support-only XGBoost
uses its original ordinary population and retained support row IDs; this
adapter does not substitute the separate forest support-partition RNG law.
Independent-ancestor references evaluate the declared query population using
the original fitted functions, not the historical fitting population.

`mode="matched"` retains the existing shared-exogenous comparison semantics.
`mode="population"` generates the existing fresh counterfactual population
using the same original fitted functions. Neither mode trains new models.
Soft changes perturb explicitly selected exported function parameters. The
original fitted model and parameter samples remain unchanged in `source`;
the changed function is recorded separately in `policy.runtime`.

Source and policy budgets, exact runtime binding and source identity are
checked before retained-source replay. Saved receipt decoding admits typed
raw/snapshot costs before restoring either policy or fitting RNGs. Failed
sampling preserves caller RNG states.

## Scope and evidence

`tests/priors/test_population_xgboost_policy.py` covers actual fitted-versus-
placeholder bounds, all four runtimes and three populations through saved
pair replay, soft no-refit checks with backend training forbidden, source
custody tampering, identity/geometry/resource refusals before RNG restoration,
caller RNG rollback, and saved-run resume.

This adds no automatic refit, independent reference calibration, observation
wrapper, actual `BatchGraphRecipe` policy adapter or explorer construction
controls. It makes no downstream training-benefit claim. The XGBoost mode
named `batch-refit-reference` refers to its original fitting lifecycle; it
does not mean this policy refits models or implements actual batch-network
policy composition.

Local qualification on the publication parent `489efa24` plus this change:
113 focused cases passed across the new policy suite and the six existing
population XGBoost construction, fitting, parameter, identity and admission
suites. The new suite contains 19 cases; its slowest case took 1.37 seconds
in this combined focused run. Only the metadata-before-restore refusal case
is added to the default fast manifest. Full combined `make check`, training
smoke and evaluation smoke for the eventual integration are pending; this
is not an integrated or downstream model-performance qualification.

The initial public-seam test failed because
`priors.sample_population_xgboost_policy` did not exist. During development,
two test-harness mistakes were corrected: the pair card field is `card_json`,
and short source references are already refused by the typed request
constructor. Neither was a passing source behavior claimed as a defect.
