# Finite environment assembly

`EnvironmentAssemblyRecipe` implements the equal-per-environment support/query
assembly component of TAFFY Appendix A.2/Table 3 (inventory `TA.boundary.05`).
The implicit base is environment zero; callers explicitly provide zero to three
additional label/covariate/conditional weight plans or fresh-population hard/soft
intervention recipes sharing that base. No environment ID enters the features.

Each environment contributes an independently balanced share of both context and
query rows. With a remainder, lower environment IDs receive one extra row.
Member source indices, identities, seeds, full metadata, generated-row counts and
split quotas are retained. The final row order is context followed by query.
Inputs, targets and underlying scores are copied unchanged. Probabilities are
absent: an underlying member posterior is not the environment-mixture posterior.

The configured base mechanism is frozen; new task IDs draw new populations and
member seeds, not new functions. Reweighting samples with replacement from a finite
joint pool. Distinct emitted row indices can therefore have identical underlying
pool rows, including across splits. This is the declared empirical environment
law; it is not evidence of independent fresh observations. Full-size populations
are generated for each member before quotas are selected; cost accounting must
include discarded rows. Aggregate admission reserves all member populations and
retained selection/provenance before generation.

This component does **not** claim the complete TAFFY prior: callers choose members
explicitly. The paper's half-single-environment mixture, uniform choice of two to
four environments and uniform selection among five operators are not defaults of
this explicit assembly interface. Hard/soft parameter laws remain caller-authored;
source-undisclosed laws are not invented. Direct target interventions and matched
interventions are refused; this path uses fresh environments with propagated
structural targets. End-to-end predictive benefit remains unmeasured.

## Reproduce the delivery witness

```bash
python scripts/run_check.py python scripts/environment_assembly_walkthrough.py \
  --out /tmp/r0-environment-assembly-example
```

Six actual tasks cover all three task types, four-environment reweighting, and
three-environment hard/soft interventions. Literal split quotas and separately
replayed public member tasks check every selected input and label; support/query
source-index membership is verified. Saved and online tensors/recipe identities,
source inspection and zero-work archive resume pass. No learner is updated.
The compact receipt is `docs/examples/environment-assembly/report.json`.

Source: [TAFFY Appendix A.2](https://arxiv.org/html/2610.07559v1).
