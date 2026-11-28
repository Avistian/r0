# I2 categorical converter audit

All 20 required `I2.category` records are mapped below to numerical components
or configurable catalogs. The source-compatible nonfinite-logit option is now
explicitly versioned alongside legacy rejection. This is not a claim that the
complete paper prior is reproduced; latest-head full-suite acceptance is pending.

The checked source is the pinned [TabICL converter implementation](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/graph_lib/_converter.py).
Public construction uses `CategoricalConverter`, `CategoricalConverterPrior`,
`ConvertedGraphRequest` and `sample_converted_graph`. Implementation files are
under `src/r0/modules/priors/lib/`.

| Inventory ID | Current implementation | Qualification |
| --- | --- | --- |
| I2.category.01 | `neighbor_id` | Nearest prototype selects capture; original input remains descendant state. |
| I2.category.02 | `neighbor_disc` | Selected prototype becomes descendant state. |
| I2.category.03 | `neighbor_func` | A frozen cheap function transforms selected prototypes. |
| I2.category.04 | `neighbor_int` | Category index broadcasts over the converter span. |
| I2.category.05 | `softmax_id` | Injected uniform selects capture; original input remains descendant state. |
| I2.category.06 | `softmax_disc` | Selected retained embedding becomes descendant state. |
| I2.category.07 | `softmax_int` | Sampled category index broadcasts over the converter span. |
| I2.category.08 | Singleton `CategoricalConverterPrior.modes` | Explicit one-mode catalog, rather than a string selector alias. |
| I2.category.09 | Four neighbor modes in `modes` | Explicit subset preserves its named categorical request. |
| I2.category.10 | Three softmax modes in `modes` | Explicit subset preserves its named categorical request. |
| I2.category.11 | Default seven-mode catalog | All modes are enabled; custom nonempty subsets also work. |
| I2.category.12 | `all_features=True` | Neighbor input width equals declared category count, as in the pinned source; it does not mean every channel in a wider node. |
| I2.category.13 | `all_features=False` | Named local logarithmic width draw, floor convention, upper bound exclusive. |
| I2.category.14 | Original input representation | Both `_id` modes preserve the latent slice and its moment limitations. |
| I2.category.15 | Selected center representation | Independent calibration-row permutation retains prototype identity. |
| I2.category.16 | Transformed center representation | Post-function calibration retains selected-center multiplicities. |
| I2.category.17 | Broadcast index representation | Width-preserving numeric state is distinct from typed category capture. |
| I2.category.18 | Standardized stochastic softmax | Frozen mean/scale, sampled positive factor and an explicit uniform per emitted row. Frozen calibration and inverse-CDF sampling are adaptations. |
| I2.category.19 | Log-positive-weight class bias | Fitting uses `log(weight + 1e-4)` and retained weight realization. This does not guarantee marginal class frequencies. |
| I2.category.20 | Explicit source nonfinite-logit replacement | `categorical-converter-source-logits-v1` standardizes first, applies factor/bias, then replaces nonfinite logits with zero. Legacy v1 still rejects. |

## Evidence and boundaries

`test_categorical_converters.py` checks all seven modes against separate NumPy
nearest-distance or softmax/CDF equations. It checks descendant representations,
actual graph generation, typed archive save/reload, changed episode splits,
original-prefix stability, tampered representatives, four-stream rollback and
ancestral replay. Its legacy overflow case explicitly proves rejection.
`test_converter_source_logits.py` separately checks source replacement, operation
order near overflow, fixed-uniform categories, all three descendant representations,
saved typed tasks and traces, sampled-policy replay and policy tampering. A separate moment counterexample prevents bounded category captures
from falsely certifying an unchanged heavy-tailed descendant state.

The focused audit also runs `test_converter_trace_contract.py`,
`test_converter_uniform_trace.py` and `test_converter_post_admission.py`. These
cover original-row trace identity, emitted uniform provenance and nested function
admission. Retained output is gitignored in
`docs/evidence/issue-28-i2-category-audit/`.

`categorical_converter_plans.py` validates mode catalogs and owns mode/width
choices before graph allocation. `categorical_converter_realization.py` freezes
prototype rows, transformed-center functions, standardization, embeddings and
weights. Existing singleton-mode tests cover each family; they do not establish
statistical frequencies for every multi-mode catalog or the full source prior.

## Explicit source replacement policy

The earlier planning document selected strict rejection as an r0 adaptation. That
adaptation did not implement source replacement. The new option preserves legacy
rejection and old serialized fields while assigning distinct versions to source
behavior:

- Authored softmax converter: `version="categorical-converter-source-logits-v1"`.
- Sampled converter prior:
  `version="independent-category-converter-source-logits-prior-v1"`.

The prior binds this behavior to all selected softmax modes. Neighbor modes retain
their original equations and converter version. An authored neighbor converter
rejects the softmax-only source version. Complete sampled replay binds the request,
plans and realized converter policy; changing only the saved policy rejects.

Source mode standardizes before applying the factor, preserving the source
arithmetic order even near overflow. Nonfinite resulting logits become zero before
softmax. Finite input validation, invalid uniforms and nonfinite descendant-state
rejection remain separate contracts. Trace headers name each source converter's
policy and score nodes contain the effective logits used for probabilities.
Old strict traces retain their previous structure.

The focused evidence is under `docs/evidence/issue-28-source-logits/`, including a
before/after full legacy sampled-graph/task/trace digest. The new option does not
claim upstream batch fitting: independent frozen calibration and explicit
inverse-CDF emission remain named adaptations. Source replacement can retain a task
that strict rejection would reject; its identity therefore includes the policy.
