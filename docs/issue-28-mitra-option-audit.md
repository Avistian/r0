# Mitra option audit

This maps all 23 `REQUIRED_28` M1 records in the finite source inventory to
current entry points and checked behavior. It does not certify the complete
paper training distribution, production capacity, or all #28 requirements.
Source: [Mitra v1 Appendix A.2 and Algorithms 2–5](https://arxiv.org/html/2510.21204v1#A1.SS2).
The paper distinguishes fitted tree priors from directly constructed forests.
Its prose and pseudocode differ on class starts and forest lifetime; both
interpretations remain named, selectable options.

## Fitting laws and backend families

`MitraRecipe` composes `PopulationTreePlan`, `MixedFitPopulation`, a retained
fit, and fresh prediction rows. `generate_mitra_population` exposes the same
fit/predict composition without task wrapping.

| Inventory ID | Implemented behavior | Evidence and qualification |
| --- | --- | --- |
| M1.root.01 | Gaussian continuous fitting inputs | `fitted_population_draws.py`; numeric mean/scale are explicit controls. |
| M1.root.02 | Geometric categorical cardinalities and multinomial feature draws | `MixedFitPopulation`; uniform masses or named Dirichlet extension, retained draws and no clipping above caps. |
| M1.root.03 | Multinomial classifier fitting targets | Declared or geometric cardinality; target masses and codes retained. No class injection. |
| M1.root.04 | Gaussian regressor fitting targets | Separate target mean/scale and target stream; no use of prediction labels. |
| M1.tree.01 | Fitted DT classifier | `PopulationTreePlan(family="dt", task="classification")`. |
| M1.tree.02 | Fitted DT regressor | `PopulationTreePlan(family="dt", task="regression")`. |
| M1.tree.03 | Fitted ExtraTrees classifier | `PopulationTreePlan(family="extra_trees", task="classification")`. |
| M1.tree.04 | Fitted ExtraTrees regressor | `PopulationTreePlan(family="extra_trees", task="regression")`. |
| M1.tree.05 | Fitted gradient-boosting classifier | `PopulationTreePlan(family="gbdt", task="classification")`; insufficient observed classes reject without retry. |
| M1.tree.06 | Fitted gradient-boosting regressor | `PopulationTreePlan(family="gbdt", task="regression")`. |
| M1.tree.07 | Fitted random-forest classifier | `PopulationTreePlan(family="rf", task="classification")`; probability-mean backend rule is distinct from direct-forest majority. |
| M1.tree.08 | Fitted random-forest regressor | `PopulationTreePlan(family="rf", task="regression")`. |

`test_mitra_population.py::test_fresh_predictions_match_backend_and_preserve_category_laws`
reconstructs all eight sklearn estimators and compares predictions on fresh
inputs. Other checks exercise frozen JSON replay, raw custody, pre-fit resource
rejection and rollback of all four streams. `test_fitted_lifecycles.py` checks
mixed fitting, category support, geometric targets and explicit Gaussian scales.
`test_mitra_task.py` checks native target semantics, task/source identity,
archive replay without fitting, resume and combined forest/population admission.

These are explicit r0 choices where the source does not specify settings:
backend hyperparameters, geometric probability, Gaussian parameters, category
masses and shared fit/prediction feature-law lifetime. Fresh values reuse the
fit's feature layout and probability vectors; independent layout resampling
is not supplied by this policy. Current fitting and prediction limits are
1–1024 and 16–20000 rows respectively for standalone tasks.

## Direct forest mechanisms and ownership

`RecursiveForestPlan` constructs the mechanisms; `DirectForestRecipe` combines
them with feature-only populations and native standalone tasks.

| Inventory ID | Implemented behavior | Evidence and qualification |
| --- | --- | --- |
| M1.tree.09 | Recursive split intervals | Literal tree oracle; path-local sibling interval copies are an explicit reconstruction. |
| M1.tree.10 | Minimum depth | Terminal decisions cannot truncate below the bound. |
| M1.tree.11 | Maximum depth | Construction and replay enforce depth and whole-forest geometry. |
| M1.tree.12 | Early-terminal probability | Explicit probability; terminal draws retained. An unspecified hyperprior is not invented. |
| M1.tree.13 | Random-start cyclic class leaves | `source="mitra-prose-v1"`, `class_assignment="random-start-cycle"`. |
| M1.tree.14 | Zero-start cyclic class leaves | `source="mitra-algorithm4-v1"`, `class_assignment="zero-start-cycle"`; unused starting draw retained. |
| M1.tree.15 | Gaussian regression leaves | Configurable mean/scale; vector leaves are an r0 extension. |
| M1.tree.16 | Majority class vote | Explicit ties and native category codes, without probability claims. |
| M1.tree.17 | Mean regression output | Literal traversal and averaging oracle. |
| M1.tree.18 | One frozen forest across rows | `lifecycle="frozen-function"`; standalone tasks and shared graph adapters exist. |
| M1.tree.19 | Independent row-owned forests | `lifecycle="fresh-forest-per-row"`; standalone original-row binding and internal DAG descendants exist. |

`test_recursive_forest.py` compares complete sampled trees and final RNG states
with a literal oracle across five engines; it also checks threshold boundaries,
ties, depth/terminal extremes, raw-budget rejection and tampered records.
`test_direct_forest_task.py` checks both source conventions, both lifetimes,
and both task kinds, using independent traversal, plus archive/resume and limits.
`test_recursive_forest_graphs.py` and `test_recursive_population_dags.py` exercise
shared functions, row-owned internal nodes, categorical descendants and retained
intervention identities. Row-owned forests are not serialized as one shared function.

## Delivery boundaries

M1.boundary.02 and .03 now have standalone generation, save/reopen/resume and
versioned campaign cells: V3 adds 32 fitted Mitra cells; V4 adds 24 direct-forest
cells. The current Colab notebook includes these via its pinned V4 generator.
UI/explorer extensions belong to #126.

M1.boundary.01 remains open: authored quotas, exact content-duplicate checks and
a successful pilot do not establish the paper's learned diversity/distinctiveness
criteria or downstream generalization. Broader mixture selection, coverage
qualification and 100M cost/capacity work remain #29–30 requirements.

The focused audit logs are retained under ignored
`docs/evidence/issue-28-mitra-option-audit/`. They are not latest-head full-suite
acceptance or a claim that every source option across #28 is complete.
