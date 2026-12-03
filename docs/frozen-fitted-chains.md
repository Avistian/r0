# Nested policies on frozen fitted sources

`sample_intervention_chain(parent, request, basis="current", ...)` now accepts these complete frozen source envelopes:

- `fitted-functional-causal-v1` and `sampled-fitted-functional-causal-v1`
- `population-fitted-functional-causal-v1` and `sampled-population-fitted-functional-causal-v1`
- `xgboost-fitted-functional-causal-v1` and `sampled-xgboost-functional-causal-v1`

The existing `intervention-chain-r0-v1` archive retains the complete original source, including fits, fit identities, ancestor input tables and any parameter-sampling receipts. Each step retains its immediate parent identity. Original fitting records describe the original function; soft policies edit exported parameters without claiming that the modified function was fitted again.

`basis="origin"` measures or edits against the frozen origin. `basis="current"` uses the accumulated prefix. Later hard writes replace the same addressed location; soft equation edits preserve hard clamps and disjoint parameter edits. Target calibration remains tied to the original source through the existing chain execution path.

For support-only populations, an edited runtime retains the support/query stream contract. Hard-policy requests require `bounds_lifecycle="source-reference-population"` and the complete episode row count. The declared reference seed/task identify the current query episode: they need not equal the original fit seed/task. Prefix reference evaluation uses the retained partition and actual current equations. An authored edited runtime is not a replacement for the complete fitted origin receipt.

Use the existing public `recipe_from_dict`, `generate_task`, generation request/save/load and `explain_generation` interfaces for replay and inspection. Inspection separates origin, immediate parent and current values. Invalid full-episode metadata is rejected before source snapshots are restored; failed sampling preserves caller RNG states.

## Evidence and limits

The new public tests exercise all six source versions, actual exported function changes, retained hard clamps, absence of new backend fitting, complete source equality and strict JSON replay. The support case generates a saved artifact at query seed/task 43/47 while retaining original fit identity 37/41, checks both basis choices against actual generated values, reopens and inspects it, and rejects tampering. A counterfactual removing only support-contract propagation fails with a different current-reference bound. See [retained evidence](evidence/issue-126-frozen-fitted-chains/README.md).

These are frozen-source operations. They do not request new fitting events, establish training usefulness, or implement arbitrary wrapper composition. The separate `XGBoostPopulationGraph` / `SampledXGBoostPopulationGraph` envelopes, actual batch-graph chains, observation wrappers and categorical fitted-source extensions are outside this slice. Existing explicit APIs for other lifecycle changes remain separate. All new full workflows are exhaustive tests; the fast default suite is unchanged.
