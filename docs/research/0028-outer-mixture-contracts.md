# #28 source-qualified outer mixture contracts

Checked 2026-11-29 against the versions pinned in
[the inventory](0028-source-option-inventory.md). Documentation-only inspection;
no generators or training were run. These are composition contracts, not claims
that available r0 components reproduce complete paper generators.

## Source findings

| Record | Verified outer weights | Selection unit and qualification |
| --- | --- | --- |
| `I1.boundary.01` | MLP SCM `0.70`, tree SCM `0.30` | Dataset/table-level composition. The paper describes these proportions; the pinned config sets `mix_probs=(0.7, 0.3)`. Neither inspected item establishes exact finite quotas, independent draws, or batch grouping. |
| `F1.boundary.06` | **UNKNOWN from the specified evidence** | TabForestPFN trains on both original TabPFN synthetic datasets and forest-generated datasets. The cited paper and pinned forest component do not specify an outer selector or numerical weights. Do not silently substitute `0.5/0.5`. |
| `M2.outer.06` | Base TabPFN/SCM `0.35`; Hybrid SCM `0.35`; DT, ExtraTrees, gradient boosting, RF, directly sampled RF **each `0.06`** | Explicit categorical draw of one generator for each task/table. Table 2 is qualified as **classification**; do not automatically assert this exact recipe for regression. |

For I1, §4.1 describes the tree component as XGBoost regressors fitted on
Gaussian fake targets using parent values, with predictions becoming children.
Thus a standalone target tree is not interchangeable with that component.
Sources: [TabICL v1 §4.1 and Appendix B](https://arxiv.org/html/2502.05564v1),
[pinned I1C configuration](https://github.com/soda-inria/tabicl/blob/9530bd65a7b806f6ad4f9f4335af745577e9d3cc/src/tabicl/prior/_prior_config.py).

For F1, the original TabPFN branch means its **synthetic prior**, not predictions
from a trained TabPFN model. The paper's doubling of training steps for the
combined model does not establish mixture weights. The pinned forest source
constructs one fitted `DecisionTreeRegressor`; its `n_estimators` argument does
not construct an ensemble. Sources:
[F1 §§3.1, 4.1, 5 and A.4](https://arxiv.org/html/2405.13396v1),
[pinned F1C forest component](https://github.com/FelixdenBreejen/TabForestPFN/blob/53114795d3c96f87348a7ccbb675665e9d3e5243/tabularbench/data/synthetic_generator_forest.py).
An outer-wrapper/config source is still needed before assigning exact F1
weights or categorical-versus-scheduled selection semantics.

For M2, the hand-selected outer weights are distinct from its within-table
Hybrid SCM mechanism mixing. Collapsing the five tree families into one unnamed
30% branch would lose component identity. Source:
[Mitra-v2 v1 §2.2, Table 2 and §2.3](https://arxiv.org/html/2609.04540v1).

## Current r0 API comparison

- [`CoveragePlan` / `coverage_allocations`](../../src/r0/modules/generation/lib/coverage.py)
  reserve minimums, then use exact integer largest-remainder allocation with
  stratum-key tie breaking. Counts describe **requested attempts**, not accepted
  outputs. Strata occupy contiguous ID ranges. This is a finite quota plan,
  not a per-table categorical selector.
- [`quota_counts`](../../src/r0/modules/generation/lib/coverage_hierarchy.py)
  can encode ratios `7:3` or `35:35:6:6:6:6:6`. With zero floors and totals
  divisible by 10 or 100 respectively, counts match those proportions exactly.
  That arithmetic correspondence does not establish the paper's selection law;
  nonzero floors can alter proportions.
- [`sample_coverage_mixture`](../../src/r0/modules/generation/lib/mixture_sampling.py)
  draws Gamma masses once, normalizes them, then allocates finite quotas.
  Concentrations replace fixed template weights. Concentrations proportional
  to a paper recipe are therefore not fixed paper probabilities.
- [`generator_campaign`](../../src/r0/modules/generation/lib/campaign.py)
  explicitly identifies its quotas as r0 choices, not paper weights.

## Delivery implication

Retain these three records as pending source-composition evidence. A fixture
must bind source/version, component identities, selector lifecycle, exact
weights where established, and component qualifications. A quota adaptation
may be useful but must say so. For M2 categorical fidelity requires a recorded
per-table component draw; generic family availability or matching quota totals
cannot close that contract. I1's exact selector lifecycle and F1's weights and
selector remain unverified by this bounded inspection. Complete paper-prior
reproduction remains a separate, stronger claim.

## Later selector implementation

The [categorical source runner](../issue-30-categorical-sources.md) now records
one task-addressed component draw and binds it to the selected source request,
using the existing grouped archives and resume checks. This supplies the missing
selector primitive and runnable integration. It does not resolve I1's exact
historical selector lifecycle, F1's undisclosed weights, or the complete named
component profiles required for the three paper-mixture fixtures above.
