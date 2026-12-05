# How many broadly different datasets can the current generator express?

Source inspected: `defcee7b5733ec8d20f7076f684b4b77dbe07bb2` on `feat/composable-dataset-families`, 2026-12-05. This is a breadth estimate, not a throughput estimate. All implementation references below refer to that revision. No training, cloud calls, installation or large dataset generation was performed.

## Answer

The implementation is **not restricted to 48 kinds of dataset**. Even a narrow slice supports **13,122 discrete mechanism assignments on one fixed graph**, or **1,679,616 mechanism/observation-view cells**. Independently, just nine scalar causal nodes support **268,435,456 distinct directed graph structures** in an explicitly constructible subset. These counts exclude seeds, sampled coefficients, larger graphs, neural architecture variation, most function families and observation transformations.

Consequently, 100 million tasks need not exhaust the generator's structural/configuration supply. However, **268 million graph structures does not establish 268 million rich prediction problems**, nor that today's sampling recipe reaches a useful fraction of them. My practical assessment is: there is enough implemented expressive capacity to justify designing a broad 100M-task corpus; there is not yet evidence that drawing 100M times from the present catalog mixture will deliver that breadth. The immediate missing piece is a measured, deliberately balanced distribution over useful regimes, rather than simply more random seeds or catalog entries.

The most defensible numeric estimate today is therefore **tens of thousands of discrete mechanism patterns, millions of mechanism/view configurations, and hundreds of millions of small graph structures already expressible**. The number remaining after predictive equivalence, degeneracy and downstream usefulness checks has not been measured. These are separate scales of breadth, not three estimates of the same quantity.

## A constructive graph count, with constraints

Use `JointGraphRequest` with `n` scalar nodes, a mandatory chain `0 -> 1 -> ... -> n-1`, and independently include/exclude each forward skip edge `j -> i` with `j < i-1`. Observe node 0, target node `n-1`; intermediate nodes are hidden. Every node and every edge is on a path to the target, so the count does not arise from adding disconnected, irrelevant components. All graphs have a unique topological order because of the mandatory chain, so two different edge sets cannot become identical just by relabeling their vertices.

There are `n(n-1)/2` possible forward edges and `n-1` mandatory edges:

`G(n) = 2^[n(n-1)/2 - (n-1)] = 2^[(n-1)(n-2)/2]`.

| Scalar nodes | Optional skip edges | Distinct graph structures |
|---:|---:|---:|
| 6 | 10 | 1,024 |
| 8 | 21 | 2,097,152 |
| 9 | 28 | 268,435,456 |
| 10 | 36 | 68,719,476,736 |

This is a lower bound on **authorable structural configurations**, not a lower bound on successfully generated, semantically distinct, learnable tasks. The validator accepts distinct earlier-node parents and arbitrary valid readouts; the sampler builds mechanisms on that supplied DAG. Sources: [graph request](../../src/r0/modules/priors/lib/joint_graph_request.py), [geometry validation and planning](../../src/r0/modules/priors/lib/joint_graph_plans.py), [graph construction](../../src/r0/modules/priors/lib/joint_graph_sampling.py).

An executable request construction is:

```python
from r0.modules.priors import JointGraphRequest, JointFunctionPrior, JointRootPrior
from r0.modules.priors.lib.linear import LinearRecipe

n = 9
skip_mask = 12345  # Any integer in [0, 2**28); a graph identity, not a seed.
optional = [(j, i) for i in range(1, n) for j in range(i - 1)]
selected = {edge for k, edge in enumerate(optional) if skip_mask >> k & 1}
parents = tuple(
    tuple(j for j in range(i) if j == i - 1 or (j, i) in selected)
    for i in range(n)
)
request = JointGraphRequest(
    task=LinearRecipe(features=1, signal_features=1, active_features=1),
    parents=parents, widths=(1,) * n,
    observed=((0, 0),), target=((n - 1, 0),),
    root_prior=JointRootPrior(
        families=("gaussian",), function=JointFunctionPrior(functions="lin")
    ),
    function_prior=JointFunctionPrior(functions="lin,quad,tree"),
    mode="local",
)
# The current public sample_joint_graph(request, named_rng=..., raw_rng=...,
# calibration_rng=..., fit_rng=...) materializes a sampled mechanism on this DAG.
# Full construction is subject to its own costs and numerical checks.
```

### Cheap checks actually performed

Using `PYTHONPATH=src .venv/bin/python`, exhaustively constructed all **1,024** six-node requests; all passed. Also constructed the maximally dense requests at n=8,9,10 and ran `CausalLimits.admit_dimensions` with 64 rows, 256 calibration rows, one feature, one output, and default limits. Results:

| n | Base geometry parameters | Base estimated working bytes |
|---:|---:|---:|
| 8 | 44 | 153,088 |
| 9 | 54 | 170,752 |
| 10 | 65 | 188,544 |

The current default limits are 1,024 nodes, 1,024 channels/node, 8,192 total channels, 1,000,000 parameters and 256 MiB estimated working memory. Every subset of the dense graph satisfies these geometry bounds because removing edges only lowers these costs. **These tiny estimates exclude sampled function plans, raw ledgers, population fitting and other extra allocations. They are not RSS measurements or full generation admission.** No assertion that all 268M full constructions succeed is made. Source: [causal limits](../../src/r0/modules/priors/lib/causal_limits.py).

## A second count that varies mechanisms and predictor views

Fix a nine-node chain. Fix the root transformation to a linear map. Choose:

- Root base: uniform or Gaussian, **2** choices. Exclude scalar ball and covariance variants here to avoid easy duplicates.
- At each of the eight non-root nodes: linear, quadratic or tree mechanism, **3** choices per node.
- Observe the root and any subset of the seven intermediate nodes: **2^7 = 128** choices. Always keep the final node as the unobserved scalar regression target.

Therefore `2 * 3^8 = 13,122` mechanism-family assignments, and `2 * 3^8 * 2^7 = 1,679,616` mechanism/view cells. All 128 view requests and each individual root/function selector were constructed successfully in the cheap check. The count follows the per-node selector loop; it is not an exhaustive generation experiment. Use `mode="local"` to give repeated categorical choices separate draws. In `global` mode a repeated catalog can reuse the same categorical unit and collapse assignments; default shared meta preferences can also strongly concentrate them. Sources: [root families](../../src/r0/modules/priors/lib/joint_root_plans.py), [function catalog](../../src/r0/modules/priors/lib/joint_function_prior.py), [per-node planning](../../src/r0/modules/priors/lib/joint_graph_plans.py), [categorical sampling](../../src/r0/modules/priors/lib/categorical_sampling.py).

This is a **conditional support count**, requiring nondegenerate finite parameter realizations that survive complete construction. Root bases, function assignments and observation subsets are compatible in the request API; no claim is made that every random realization is useful. Do not multiply this count by the graph table and call the result a richness score. Most importantly, observing additional nodes changes the information available to predict the target: these are more meaningful regime changes than renaming columns, but can still be redundant when the visible nodes deterministically encode one another.

## Why the sampler matters as much as the support

The explicit graph API does not automatically schedule the graph subset above. Existing topology laws are different:

- Forward Bernoulli DAGs can choose each earlier edge independently. With nine nodes and `p=0.25`, the probability of containing all eight mandatory chain edges is `0.25^8 = 1/65,536`. Even **100M nine-node draws would yield only about 1,526 members** of this particular chain-plus-skips subset before rejection. This is an illustrative calculation for that specified topology recipe, not an estimate of the actual corpus recipe. At p=0.5 it would be about 390,625. Other graphs outside this subset can of course be useful.
- Cauchy-logistic DAGs give edges probabilities determined by shared global/receiver/source terms. They support broad forward graphs but do not distribute probability uniformly over them.
- The log-size/Gamma topology hyperprior returns a **redirection** graph prior. Those graphs have at most one parent per non-root node; they do not have the multi-parent skip-edge support counted above.

Sources: [forward/layered/redirection graph sampler](../../src/r0/modules/priors/lib/causal_graph.py), [Cauchy sampler](../../src/r0/modules/priors/lib/cauchy_graph.py), [topology hyperprior](../../src/r0/modules/priors/lib/topology_hyperprior.py).

For declared cell probabilities `p_i`, N independent proposals occupy an expected `sum_i [1-(1-p_i)^N]` cells. The useful quantity is the corresponding distribution **after** resource failures, numerical failures, quality selection and task-equivalence grouping. A huge support with concentrated mass can have low effective breadth. A deterministic balanced schedule has different occupancy and should be reported as such.

## Other implemented diversity not counted above

These are independently identifiable implementation dimensions, but not a claim that their entire Cartesian product is valid:

| Dimension | Existing variation | Important restriction |
|---|---|---|
| Structural functions | MLP, tree, discretization, linear, quadratic, GP/RFF, EM, product; product children and broader Kumo combinations | Function/fit costs and dimensions constrain compositions |
| Parent composition | Concatenation; sum/product/max/logsumexp; extended mean/weighted/neural reductions; MITRA joint plus parent projections | Source-specific catalogs and parent-count rules differ |
| Roots and innovations | Gaussian/uniform/Student-t/mixture inputs, ball geometry, correlated factors; structural noise scale and response | Root-law choices and innovation choices are different APIs; do not assume interchangeability |
| GP behavior | RBF, Matérn variants, rational-quadratic, spectral and Gibbs kernels and combination machinery | Finite feature approximations and population GP paths have different costs/semantics |
| Network architecture | Hidden width/depth hyperpriors, shared-output and dropout profiles | Default hyperprior bounds are not evidence of full Cartesian success |
| Observation process | 19 ordered stage types, including measurement, masks, encoding, query shifts, target noise, confounding and subgroup effects | Order, continuous/categorical type, target origin and resource contracts matter |
| Measurement/missingness | 23 measurement-map names; 11 missingness modes, including MAR/MNAR and censoring | Many have parameter/domain prerequisites; an identity affine map adds no richness |
| Prediction task | Regression, binary, multiclass; class count, context size, visible/hidden channels | Multiclass requires matching score-channel geometry; it is not a free multiplier of the scalar-target example |

Sources: [functions](../../src/r0/modules/priors/lib/joint_function_prior.py), [parent composition](../../src/r0/modules/priors/lib/parent_composition_plans.py), [inputs](../../src/r0/modules/priors/lib/inputs.py), [exogenous laws](../../src/r0/modules/priors/lib/exogenous.py), [kernels](../../src/r0/modules/priors/lib/kernels.py), [network hyperpriors](../../src/r0/modules/priors/lib/network_hyperprior_records.py), [observation stages](../../src/r0/modules/priors/lib/observation_sequence.py), [measurements](../../src/r0/modules/priors/lib/measurement_pipeline.py), [missingness](../../src/r0/modules/priors/lib/missingness.py), [task geometry](../../src/r0/modules/priors/lib/linear.py).

The wider implementation also includes fitted/population forests and direct forest recipes; those are outside the little joint-graph counting construction and should not be erased by reporting only its eight function families. Sources: [population forest sampling](../../src/r0/modules/priors/lib/population_forest_sampling.py), [direct forest recipe](../../src/r0/modules/priors/lib/direct_forest_recipe.py). This note inventories dimensions relevant to the estimate, not a certification of every public generator route.

## Where structural counts overstate richness

An all-linear hidden chain with Gaussian innovations can reduce to a simple linear-Gaussian prediction problem; adding edges does not create a new kind of task. A tree can fail to split the sampled support. A deep nonlinear chain can saturate, lose the root signal, or behave almost linearly on observed rows. Many differently parameterized graphs induce practically indistinguishable `P(Y|X)`. Independent hidden noise can make a task unlearnable; no hidden noise can make intermediate observations redundant. Class adapters can yield highly imbalanced or effectively single-class finite samples. Invertible feature transforms may preserve information while changing the learner's statistical difficulty. These are reasons to measure both mechanism and predictor behavior, not to interpret a configuration fingerprint as semantic uniqueness.

Nor does multi-node causal structure alone establish relational database breadth: these counts are for tabular predictor views, not counts of PK/FK schemas, temporal prediction problems or real-world domains. Requirements include regression/binary/multiclass and synthetic pretraining; the counts do not validate downstream transfer. Sources: [glossary definitions of task equivalence and generator coverage](../../GLOSSARY.md), [requirements](../requirements.md).

## An inspectable breadth diagnostic before scaling to 100M

Use a bounded pilot, separately authorized for its actual cost. Suggested design: **1,000 intentional coarse regime cells × 10 independent mechanism draws × 3 observation/context draws = 30,000 episodes**. This is a proposed pilot allocation, not an estimate of 1,000 already-proven useful families and not work run in this note. Build the cells from compatible subsets of function composition, graph motifs/depth/fan-in, observed/hidden information, root tails/multimodality, categorical geometry, noise, missingness, shift, context size and task type. Do not force a full Cartesian grid.

Retain an inspectable row for **every proposal**, including failures, with:

1. Canonical ancestry restricted to observed/target ancestors; node mechanisms, widths, observed/hidden roles, target type; remove arbitrary IDs, seeds and column permutations from the structural signature.
2. Realized signal dimension, nonlinear/interacting effects, target variance or class entropy, class occupancy, missingness, support/query shift, estimated noise-to-signal and visible-target dependence. Use held-out generated probe rows or declared mechanism truth where valid; do not infer Bayes difficulty from one learner's error.
3. A normalized behavioral fingerprint: compare conditional responses/noise or perturbation effects on compatible probe domains, plus several cheap model learning curves. Align schema and target conventions before comparing; heterogeneous tasks need stratified distances, not one universal embedding.
4. Near-duplicate cluster and multiplicity, proposal/accepted/selected counts, refusal reasons, and task cards for medoids, tails and failures. Repeated observations of one mechanism remain linked to that mechanism.
5. Occupied cells; entropy-effective count `exp(-sum p_i log p_i)`; inverse-collision count `1/sum p_i^2`; top-1% mass; uncovered intended regimes; per-cell acceptance. Report these separately for proposal and realized distributions, and for structural versus behavioral grouping. None is automatically a scientific usefulness score.

At **1,000** realized coarse regimes, 100M episodes would average **100,000 per regime**; at **10,000**, **10,000 per regime**; at **100,000**, **1,000 per regime**. These arithmetic scenarios make the scaling decision concrete: many draws per regime can teach estimation and uncertainty, but cannot compensate for absent regimes. Balance these levels deliberately and hold out whole mechanism/regime combinations when testing transfer. Report increasing-budget diversity discovery curves to see whether new draws still add behavior rather than only new parameter hashes.

The gaps to close are measured effective diversity and degeneracy rates, sampling mass assigned to underrepresented mechanisms, success rates under the intended resource cap, compatibility of rich compositions, and transfer evidence. This note does not use catalog-entry counts, example counts, or prior small audit success counts as estimates of any of those quantities.
