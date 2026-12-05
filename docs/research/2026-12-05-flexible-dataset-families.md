# Flexible dataset families: source comparison and explorer diagnosis

Investigated 2026-12-05. Status: primary-source and local interface diagnosis;
not implementation acceptance, source-equivalence proof, or a quality comparison.

## User requirement

The generator must expose flexible families of dataset distributions. Presets
initialize configurations; they must not restrict generation to a catalog of
worked examples. Users need fixed overrides and sampled parameters, including
shape, task, graph/network geometry, mechanisms, and observations where supported.
Use existing source-specific sampling laws by default. Label missing laws
explicitly; do not silently invent replacements. Diversity must be measured
within families and across combinations, not inferred from preset counts.
Explorer, local saved generation, notebook, and online generation must use the
same implementation. A field-unlocking patch alone does not satisfy this.

## TabICL v1-style source path

The public dataset interface separates fixed and sampled SCM hyperparameters,
exposes feature and row bounds and train-fraction bounds, and supports dataset
group/subgroup sharing. It generates an iterable stream. The MLP/tree mixture
path is separate from the graph-SCM path.
Sources: [public API](https://tabicl.readthedocs.io/en/latest/api.html#pre-training-data),
[dataset implementation](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior/_dataset.py).

Its default SCM hyperparameter configuration names actual sampling mechanisms
for activations, dropout, latent causes, depth, width, initialization and noise.
A meta-distribution is not equivalent to adding independent uniform jitter to
fixed values. The named source laws and their scope must survive adaptation.
Source: [SCM hyperparameters](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior/_prior_config.py).

## TabICLv2: distinct graph generator

The released v2 training script selects `graph_scm`, with configurable feature
bounds, class limit, row counts, train fractions, and graph-node bounds. Its stage-1
script currently specifies 1–100 features and 2–32 graph nodes. The paper describes
2–100 columns in its training runs: preserve that paper/code distinction rather
than claim exact equivalence from matching an option name.
Source: [v2 classifier stage 1](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/scripts/train_v2_clf_stage1.sh).

The v2 paper describes a hierarchy of dataset properties, random graph,
node functions, feature/target assignments, and converters. Appendix E.2 samples
shared distribution parameters for named numerical and categorical choices;
repeated choices are therefore correlated. Appendix E.3 makes feature count
configurable. Its graph and mechanism diversity is not a finite list of fixed
recipes. The source also has explicit filtering; this is a separate policy,
not something r0 should silently adopt.
Source: [paper §5 and Appendix E](https://arxiv.org/html/2602.11139v1#S5).

`PriorConfig` exposes graph-size bounds, Cauchy connectivity offset,
meta/local/global sampling modes, function catalogs, parent-function composition,
category conversion modes, numerical warping and feature-node subsampling.
Source: [graph configuration](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior/graph_lib/_config.py).

`GlobalSampler` implements the shared named sampling context. Global mode reuses
a named draw; local mode draws independently; meta mode samples a distribution
for a name and then draws from it. Numerical meta sampling uses beta-distribution
parameters with optional logarithmic and integer transformations. This sharing
is a required semantic property, not merely a UI range control.
Source: [sampling context](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior/graph_lib/_base.py).

`RandomCauchyDAG` samples connectivity propensities and edges while respecting
forward node order. The executable function dispatcher admits neural, tree,
discretization, linear, quadratic, GP, EM-assignment and product families. Inspect
that dispatcher rather than relying solely on the higher-level GraphSCM docstring,
whose listed function names differ from the executable catalog.
Sources: [graph sampler](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior/graph_lib/_graph.py),
[function dispatcher](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/prior/graph_lib/_function.py).

TabICL source links are pinned to main revision
`5cbfd7911897f727e858bafab0ebc4eca513a97c`, resolved during this investigation.
The public documentation remains mutable. This is source reading, not executed
implementation-equivalence verification. No upstream code was copied
into r0 and no upstream model/generator was executed in this investigation.

## Current r0 gap

Checkout inspected: `f49c5d9be5d55fdc40dab1c4af9742add0bc8570`.

- `generator_catalog.js` disables Features and Prediction task for all construction
  presets in the original UI. Training requests hide these controls.
- A live catalog inventory contained 11 basic recipes, 684 construction presets,
  65 saved requests and one random sampler: 761 entries in total.
- A complete browser selection pass produced zero loading errors. It ran against
  a provisional UI build that unlocked 20 causal presets: 31 visible editable
  entries, 664 visible locked entries and 66 hidden sampler/request entries.
  This is UI evidence only, not 761 generated datasets or distribution tests.
- `DatasetGeometryPlan` supports explicit normal/uniform/beta shape laws, but
  `dataset_geometry_request` rejects graph-construction requests. Task-type
  sampling and categorical geometry are outside that adapter.
- Source-specific I2 construction paths already retain addressed proposal,
  geometry, pipeline and typed-batch sampling in `i2_geometry_construction.py`.
  These are useful existing implementations, not evidence that the entire
  generator lacks flexibility or that full TabICLv2 equivalence is established.
- `campaign_shapes` supplies four fixed task shapes. `campaign_request` supplies
  genuine per-task source samplers for several families, but composing those
  facilities is not a general family-configuration interface.
- Generation graphs worked when the existing build button was invoked. Automatic
  discovery/loading was missing. A causal structure view is distinct from the
  generation-process diagram and needs its own verification.

Local sources: `src/r0/modules/explorer/lib/web/generator_catalog.js`,
`src/r0/modules/generation/lib/dataset_geometry.py`,
`src/r0/modules/generation/lib/campaign_templates.py`, and
`docs/issue-30-dataset-geometry-hyperpriors.md`.

Provisional UI edits were reverted after the user clarified the family requirement.
They are retained at `/tmp/r0-family-audit/provisional-ui.patch`; browser evidence
is under `/tmp/r0-feature-evidence/`. The running user server was not restarted.
The original explorer issues are **not fixed** by this investigation.

## Required shared interface and acceptance

A family definition must declare its source/version, fixed controls, sampling
laws and their sharing scopes, coupled shape/type constraints, resource limits,
and supported compositions. A draw produces a realized recipe plus the sampled
parameters, identities and refusal reason if invalid. Replay uses that receipt;
a fresh draw changes the family task address. Browser code does not define laws.

The explorer should expose the family parameter space and source defaults,
show what was sampled, and render the realized causal graph. Saved examples
remain replay fixtures, not the primary generation abstraction.

Verify changing features and task types through actual generated arrays and
archives; verify empirical variation in shapes, topology and mechanisms over
predetermined addresses; check shared-versus-independent parameter behavior;
retain failures without hidden retries; verify exact replay and local/online
agreement. Comparative coverage needs option-level source mappings and measured
distributions. Better downstream performance remains NOT_MEASURED.


## Kumo and Lattice: parameterized prior families

Inspected 2026-12-05; primary-source reading only. No generator executed, datasets downloaded, or model/cloud runs performed.

### Identity and evidence status

- **Kumo CONFIRMED:** NVIDIA Kumo Tabular, [2611.23001v1](https://arxiv.org/html/2611.23001v1), §3 and Appendix A. This is the intended prior behind the earlier audit citation. Source repository: NVIDIA/structured-data-models; inspected main revision `d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef`.
- **Lattice identified with strong matching evidence:** Nanjing University/Lattice Team, *Lattice: From Tabular Foundation Models to General-Purpose Predictive Systems*, [2612.02229v1](https://arxiv.org/html/2612.02229v1), released December 1, 2026. Its [official model card](https://huggingface.co/hachure-ai/Lattice) links this paper and hachure-ai/Lattice. This is a tabular foundation model, not TensorFlow Lattice. User confirmation of the proper noun has not occurred; this identification matches the requested context.

### Kumo: source-specific laws, not a few example tables

The paper describes a fresh SCM per table, with table-level preferences, graph, mechanisms, readouts, transformations and learnability selection. It builds on TabICLv2, adding distributional numerical readouts, correlated blocks and missingness. Realism augmentations are curriculum-dependent; later stages add coarsening, relabeling, high-cardinality codes and deterministic categorical selection, with heavy target tails in stage 3. Thus the effective prior includes acceptance/rejection and stage gates, not just an unconstrained product of parameter ranges. Figures displaying individual generated tables illustrate draws; they do not define fixed dataset families. [Paper §3, Appendix A](https://arxiv.org/html/2611.23001v1#A1)

#### Configuration explicitly present in source

| Dimension | Source configuration |
|---|---|
| Feature count | `UniformInt(2,100)` |
| Raw categorical fraction | `Uniform(-0.5,1.2)` |
| Maximum category count | `LogUniformInt(2,200)` |
| Classification class count | `UniformInt(2,10)` |
| Raw independent-category fraction | `Uniform(-0.1,1.1)`; correlated-category cap 9 |
| Graph nodes | `LogUniformInt(2,32)` |
| Latent width | `Correlated(LogUniformInt(1,32))` |
| Neural functions | Correlated layers 1–3, log-integer; hidden width 1–127, log-integer |
| Trees | Correlated count 1–128, log-integer; depth 1–7, integer |
| Discretization | Correlated centers 2–255, log-integer; distance exponent 0.5–4, log-uniform |
| GP approximation | Correlated `a`: log-uniform 2–20; `alpha`: log-uniform 0.5–10; 256 features |
| Augmentation defaults | Correlated blocks .30; relabel .10; coarsen .10; high-cardinality .05; heavy-tail .20 |
| Missingness defaults | Structured .20; random .01; near-empty .05; latent-driver .03 |
| Softmax argmax default | .15 |

These are `make_prior` defaults, **not automatically every training stage's effective settings**. Source also defines linear, neural, tree, discretization, quadratic, EM-assignment, GP and product function choices. [Exact configuration](https://github.com/NVIDIA/structured-data-models/blob/d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef/train/kumo/tabular/prior.py)

#### Hierarchy and dependence that a faithful family must preserve

**Numeric correlated sampling:** for each shared key, sample `t ~ U(0,1)` (clamped away from endpoints), `s ~ LogUniform(0.1,10000)`; reuse `alpha=s*t`, `beta=s*(1-t)` within the context. Subsequent quantiles are Beta(alpha,beta), then transformed by the wrapped numerical sampler. Therefore `Correlated(LogUniform(...))` is not a series of independent log-uniform draws. **Discrete correlated sampling:** one probability vector per key is drawn as `Dirichlet(s * weights / mean(weights))`, with `s ~ LogUniform(0.1,3)`; subsequent selections reuse that vector. [Correlation implementation](https://github.com/NVIDIA/structured-data-models/blob/d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef/sdm/prior/correlated.py). Function and merger mixtures default to correlated selection. [Mixture wrappers](https://github.com/NVIDIA/structured-data-models/blob/d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef/sdm/prior/functions/mixture.py)

**Schema:** fractions are clipped to [0,1], counts rounded, categorical columns selected by permutation. Independent cardinalities use log-integer draws bounded by the table's sampled maximum; correlated cardinalities share a correlated law capped at `min(maximum,9)`. Fixed feature/class-count overrides are supported. [Schema sampler](https://github.com/NVIDIA/structured-data-models/blob/d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef/sdm/prior/tabular/schema.py)

**Graph:** independent standard-Cauchy global, outgoing-node and incoming-node effects give edge probability `sigmoid(A+B_i+C_j)` for `i<j`. This couples edge probabilities through shared effects. Readout assignment first samples an eligible-node count uniformly from 1 through graph size, randomly selects eligible nodes, then assigns columns to those with replacement. [Graph sampler](https://github.com/NVIDIA/structured-data-models/blob/d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef/sdm/prior/dag.py)

**Integer semantics:** uniform integers include both endpoints. Log-uniform integers truncate `exp(log(low)+u*(log(high+1)-log(low)))`, then clamp. Replacing this with rounded log-uniform values changes the law. [Hyperparameter primitives](https://github.com/NVIDIA/structured-data-models/blob/d863a2f4c3bd387bc6dfc36a23e5a347d9f8e2ef/sdm/prior/hp.py)

**Audit scope limitation:** source implementations exist for readouts, root distributions, transformations and filtering, but this pass did not exhaustively transcribe each internal default or the complete training curriculum. Those are `AVAILABLE_NOT_YET_EXTRACTED`, not undisclosed. Source-specific numerical probability/range settings should come from pinned implementations before reproducing them.

### Lattice: mechanism disclosure exceeds sampling-law disclosure

The paper confirms online Graph-SCM families related to TabICLv2. Sampled dimensions include observations, context size, feature count/types, target specification, graph parameters, functions and readouts. Graphs have Cauchy effects; optional structural rejection requires shared feature/target ancestry. Mechanisms include linear/quadratic maps, MLPs, trees and GP approximations. Parent aggregation supports sum, product, maximum and log-sum-exp. Mechanisms stay fixed across rows of a task and change across tasks.

Categorical readout maps multiple latent components to each observed category; component scores derive from centers or coordinates, followed by stochastic selection or deterministic highest-component selection. This supports disconnected regions for one category. Lattice-MT also samples target count/schema and reads multiple targets from a shared graph; shared ancestors/pathways induce target dependence. Joint validity checks and a common context/query partition matter.

**Not specified numerically in these sections:** complete bounds, mixture weights, Cauchy scales, component-count/category-map laws, target-count/type probabilities and curriculum distributions. These cannot be inferred merely from resemblance to TabICLv2. [Paper §§2.3–2.4, 3.2–3.3](https://arxiv.org/html/2612.02229v1#S2.SS3)

The [public source tree at revision 4b4c3e33bb861279b8398c2d04e86ab35781e315](https://github.com/hachure-ai/Lattice/tree/4b4c3e33bb861279b8398c2d04e86ab35781e315) contains inference/model/application modules and examples, but no prior/training generator implementation was found in the complete recursive tree. This establishes **NOT_FOUND_IN_INSPECTED_RELEASE**, not proof that no private or future implementation exists. Application-level `sampling.py` and conditional-sampling examples are not evidence of the pretraining Graph-SCM law. The official model card calls the released code inference code. [Model card](https://huggingface.co/hachure-ai/Lattice)

### Implication for r0's family specification

Use the hierarchy `source/version → curriculum/configuration → table schema and shared hyperparameters → graph/mechanisms/readouts → row randomness → transformations → acceptance → episode split`. Preserve known law types, conditional gates, shared random variables and integer conventions. A fixed example is one draw with pinned parameters and seed; it cannot substitute for this generator distribution. For Kumo, extract missing entries from published source. For Lattice, explicitly mark missing source laws; any proposed r0 law must be labeled an r0 design choice, never attributed to Lattice. This is a design inference from the evidence above, not a claim that either source supplies this exact common interface.
