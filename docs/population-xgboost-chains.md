# Nested policies on retained population XGBoost fits

`sample_population_xgboost_policy(source, request, basis="current", ...)`
creates a `PopulationXGBoostInterventionChain`. Pass that chain back to the same
sampler to append a policy. Omit `basis` on an original source to retain the
existing single-policy interface. A chain defaults subsequent appends to current
basis.

The new `population-xgboost-intervention-chain-r0-v1` envelope retains the whole
explicit or sampled XGBoost source and ordered contextual policy receipts.
The first parent identity is the whole source fingerprint; later parent identities
include every earlier receipt. JSON decoding replays the original fit custody
and every policy from its retained initial streams before accepting the record.

- **Origin basis:** sample parameters and reference bounds from the original fitted
  runtime.
- **Current basis:** sample from actual cumulative execution, including earlier
  hard clamps and any fresh population namespace.
- Operations always apply to the immediate parent. Later writes replace matching
  clamp locations. Later soft equation edits preserve earlier hard clamps.
- Fitting data, sampled plans, tree parameters and original task controls remain
  retained. A fresh population changes the execution population; it does not
  train a new XGBoost model. Explicit refitting still requires a new construction.

All four causal families are supported: functional, native, native-vector and
converted. Support-only and batch-refit-reference chains retain their exact
fitting episode. Independent-ancestors query identities must differ from the
fitting identity. These checks occur before source RNG restoration in generation
and saved run decoding. GPU and observation-wrapper execution are not added.

Use the existing `generate_task`, `RunRequest`, `recipe_from_dict` and
`explain_generation` interfaces. Inspection executes original, immediate-parent
and current query rows through the existing cumulative hooks. Original fit tables
remain separately marked `scope="fit-population"`; their rows are not query rows.
All of this inspection is diagnostic truth, not a learner-visible input feature.

## Qualification

The initial public-seam test failed because the sampler rejected the `basis`
keyword. After implementation, the 34 focused tests passed (15 new chain cases
and 19 existing whole-source policy cases), followed by two extra regressions for
fresh-population reference values and identity refusal before source restore.
Tests cover source identity, original/current bounds, hard-to-soft clamp
precedence, all four families and all three lifecycles, saved generation/resume,
separately scoped fit traces, tampered receipts/source draws, and RNG rollback.
Targeted type checks pass. No tests were added to the fast default manifest.

Full integrated checks and actual Explorer UI are qualified separately. These
checks do not establish training benefit or claim automatic refitting.
