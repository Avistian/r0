# Issue 31: Lattice and Seldon source audit

Status: RESEARCH ONLY, 2026-12-04. Neither architecture nor implementation is
approved. This audit reads papers, public source and model metadata; it does not
execute upstream code, install dependencies, download weights/data or establish
runtime behavior. CPU speed, memory, predictive quality and checkpoint parity
are **NOT_MEASURED**. Full preprocessing/query-isolation acceptance remains
**NOT_ESTABLISHED**.

## Identity and immutable sources

“Lattice” here means the Nanjing University/Lattice Team predictive model,
[arXiv 2612.02229v1, December 1, 2026](https://arxiv.org/abs/2612.02229v1),
whose paper links to hachure-ai/Lattice. It does not mean TensorFlow Lattice,
a monotonic lattice estimator, or the older LATTICE table-to-text model.
“Seldon” means Neuralk-AI's November family,
[arXiv 2611.32257v1](https://arxiv.org/abs/2611.32257v1), succeeding its June
technical report. It does not mean the Seldon ML deployment platform.

| Artifact | Revision inspected | Evidence boundary |
| --- | --- | --- |
| [Lattice inference source](https://github.com/hachure-ai/Lattice/tree/904290aed3377a3e5d946f865f68f99f4dee5653) | `904290aed3377a3e5d946f865f68f99f4dee5653` | Source, not embedded checkpoint configuration |
| [Lattice model repository](https://huggingface.co/hachure-ai/Lattice/tree/f81f1d6cbc37bfe0c7dc079f41d757e0351153d1) | `f81f1d6cbc37bfe0c7dc079f41d757e0351153d1` | Public metadata, card and config only |
| [Lattice-tiny model repository](https://huggingface.co/hachure-ai/Lattice-tiny/tree/3fee6b24ef86e43c0e506c5223a841999112f2e9) | `3fee6b24ef86e43c0e506c5223a841999112f2e9` | Metadata and config only |
| [Neuralk inference source](https://github.com/Neuralk-AI/neuralk_oss/tree/0fc36c9289a8222d3a7507a122265be51403496b) | `0fc36c9289a8222d3a7507a122265be51403496b` | Source package identifies itself as 0.4.0 |
| [Seldon model repository](https://huggingface.co/Neuralk-AI/seldon/tree/54c8cf78e235df90f179d6d58c83297a0545f51b) | `54c8cf78e235df90f179d6d58c83297a0545f51b` | Public API metadata; gated file reads returned HTTP 401 |
| [Seldon-Mini model repository](https://huggingface.co/Neuralk-AI/seldon-mini/tree/9d917b8184d61b70f7f7352a6cc57c25d33e9936) | `9d917b8184d61b70f7f7352a6cc57c25d33e9936` | Same limitation; no gate acceptance or authentication attempted |

Pins above are independent: a GitHub revision is not a weight hash. Lattice's
public config files map task names to checkpoint filenames; they do not disclose
the entire embedded architecture. The card states that wrappers use revision
`v1.0.1`. This audit did not establish equivalence between that tag, current model
repository HEAD and any downloaded checkpoint.

## Lattice: paper disclosure and released implementation

The paper describes synthetic Graph-SCM pretraining with separate classification
and regression models. Its approximately 38M/10M configurations use three/two
interleaved column–row rounds, four/two readout tokens, width 128, and twelve ICL
blocks. Inputs combine typed Fourier values and context ECDF ranks. Context labels
enter before both table encoding and row ICL. Heads produce ten classification
logits or 999 quantiles. Training uses cross-entropy or pinball loss and a progressive
curriculum; the report names eight A100-40GB GPUs, batch 64, AdamW and Muon. Its
approximately 18M Lattice-MT adds target states and within-row target interaction,
sharing cross-row computation across outputs. MT should be considered a separate
model, not inferred from the single-output wrappers. These are author disclosures,
not independently reproduced training facts. [Paper §§2–3](https://arxiv.org/html/2612.02229v1#S2)

The following source findings are more specific than the paper-level description.

| Mechanism | Released-source observation | r0 consequence |
| --- | --- | --- |
| ECDF embedding | `_model/embedding.py` computes midranks against the sorted context prefix: `(#less + #less_or_equal)/(2*C)`, then clamps to context endpoint midranks. Cached inference retains support statistics. | An independently useful encoder option; fitting ranks on context plus queries would change the contract. |
| ECDF limitations | That implementation rejects ECDF with the variable-feature `d` path and with its internal `feature_shuffles` path. | Not a general proof that every wrapper ensemble/permutation configuration is compatible. Do not equate internal feature shuffles with all outer column permutations. |
| Interleaving | `_model_interleave/row.py` passes the context cutoff through successive column blocks. | Query cells may read context summaries after each within-row interaction; summaries must never absorb queries. |
| Output gates | `_model_gated/attention.py` derives the gate from the current query, then sigmoid-multiplies the attention output before projection. | Distinct from QASSMax score/query scaling. Gate and scaling deserve separate option IDs. |
| Attention residuals | `_model_attn_res/attn_res.py` combines depth sources with learned scores, supporting normalized softmax or optional exponential weighting. A zero scorer initializes averaging versus summation, respectively. | A separate depth-aggregation choice, not another row-attention mask. The configurable alternatives do not prove which is active in each released weight file. |

Pinned source: [ECDF embedding](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_model/embedding.py#L270),
[interleaved row blocks](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_model_interleave/row.py),
[query gates](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_model_gated/attention.py#L67),
[depth aggregation](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_model_attn_res/attn_res.py#L42).
The ECDF, gate and depth-path readings were also inspected independently by the
integrating agent; neither reading is an executed inference test.

An analytical ECDF example provides a future reviewer oracle: context `[0,0,2,4]`
yields endpoint midranks `0.25` and `0.875`; queries `1,-10,100` map to
`0.5,0.25,0.875`. With a constant context of sevens, every query's clamped rank is
`0.5`. The separate value/Fourier branch still receives its own value. These are
hand-derived expectations, **NOT_RUN**, and do not resolve missing/non-finite
preprocessing behavior.

The [classifier wrapper](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_sklearn/classifier.py#L410)
fits `LabelEncoder` on observed context labels. More classes than the model's
local capacity enter a hierarchical path with restrictions, including rejection
of KV caching in that case. The wrapper does not retain schema-declared classes
absent from context. A larger declared class space therefore needs an explicit
r0 adapter at both early label encoding and final decoding; increasing logits
alone is insufficient.

The [regressor wrapper](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_sklearn/regressor.py#L375)
fits a target `StandardScaler`, reverses that scaling for outputs, and offers raw
quantiles, mean, variance, median and requested quantiles. Some summaries use the
quantile-distribution helper, whereas the mean uses the quantile-array mean.
A scalar-only r0 head would be a different output model. This audit does not
establish distributional calibration or mathematical equivalence of all summaries.

## Seldon: paper disclosure and released implementation

The November paper describes separately trained classifiers/regressors using
only synthetic SCM tables. Seldon-Mini has four encoder rounds, width 128,
128 inducing states, four readouts and twelve width-512 ICL blocks; Seldon has
six rounds, width 256, 256 inducing states and twenty-four width-1024 ICL blocks.
Their reported sizes are approximately 27/28M and 213/215M parameters. Large
Seldon uses reduced query-side KV heads; Mini does not. The prior varies graph
mechanisms and includes missingness; training contexts contain every class.
Detailed Seldon+ architecture is undisclosed and its predictions require an API.
The report describes Mini's weight license as allowing internal business use and
Seldon's as restricted to noncommercial research/evaluation. These descriptions
are not a complete license review; gated license text was not read here.
[Paper §3](https://arxiv.org/html/2611.32257v1#S3)

| Layer or wrapper | Source observation | Contract implication |
| --- | --- | --- |
| Typed cell encoding | `ColEmbedding` groups offsets `0,1,3` cyclically. Separate numerical/categorical frequencies feed sin/cos projections; missingness has a learned group-pattern projection. | Categories still enter as numeric codes through a distinct parameter path. This is not intrinsically invariant to category recoding. |
| Missing cells | `context_mean` computes each feature's NaN-ignoring context mean and uses zero for all-NaN features; `embed` receives that saved mean. | Model-level missing-value fallback is context-only, including all-missing context. Category-code means are not categorical modes. |
| Column/row/ICL split | `encode_context` stores each round's inducing summaries and ICL context states. `predict_query` reads these, processes row-local representations, and attends to stored context keys/values. | Concrete model-level evidence for isolation and cache design; preprocessing remains a separate dependency audit. |
| Normalization and head | Config supports RMSNorm/LayerNorm, explicit widths/depths/head counts; ICL uses log query scaling and a `w → 2w → output` GELU head. Separate early and late target embeddings depend on task. | Configuration flexibility is not proof of actual gated weight settings. Head width and early labels must agree. |
| Classes | `SeldonClassifier.fit` uses `np.unique(y)`; `predict_proba` allocates columns only for `classes_`. `SeldonICL` delegates many-class handling to `sdm.models.ECOC`. | Declared-but-unobserved classes are lost. ECOC semantics require auditing the pinned dependency, not just importing its name. |
| Regression | Source exposes quantile predictions and a point mean, sorted/trimmed ensemble aggregation, and optional clipping using context-target bounds. | Returned point predictions include wrapper decisions; raw model outputs alone do not specify them. |

Sources: [cell embedding](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/model/col.py),
[context/query separation](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/model/seldon.py#L119),
[ICL and head](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/model/icl.py),
[config constraints](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/model/config.py),
[classifier](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/inference/classifier.py#L148),
[ECOC adapter](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/inference/estimator.py),
[regressor](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/inference/regressor.py).

The [README checkpoint table](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/README.md)
identifies ten-class local outputs and 999 regression quantiles. It describes
four ensemble members for Mini and eight for the large classifier. These are
released-checkpoint/interface claims, not tiny-model CPU measurements.

[SeldonRecipe](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/src/neuralk_oss/inference/recipe.py)
adds substantial behavior: type dispatch, category alignment, category-count
features above a cardinality threshold, float64 numerical preprocessing,
constant-column removal, standardization/clipping, identity/power/robust/rank-
Gaussian transforms, permutations/sign flips and a default 500-feature cut.
That default cut must not silently become r0's schema contract. Its categorical
pipeline converts processed codes to numbers; inference separately constructs a
categorical mask. A complete audit must trace this handoff and unseen-category
handling through `structured-data-models==0.2.1`, pinned in
[pyproject.toml](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/pyproject.toml#L25).
This audit did not inspect that dependency's processor/cache implementations.
End-to-end query independence and categorical-schema preservation are therefore
**UNKNOWN**, even though model-level context/query separation is explicit.

## Reproduction and licenses

| Question | Lattice | Seldon |
| --- | --- | --- |
| Released inference source | Yes, pinned above | Yes, pinned above |
| Weights inspectable in this audit | Not downloaded; public card/metadata only | Not downloaded; gated raw card request returned 401 |
| Synthetic versus real pretraining | Paper says synthetic Graph-SCM only; real evaluation and frozen upstream modality encoders are separate | Paper says synthetic only for Mini/Seldon; do not extend to undisclosed Seldon+ |
| Complete pretraining reproduction | NOT_ESTABLISHED: inspected source tree is inference-oriented; no complete matching generator/training run recipe established | NOT_ESTABLISHED: inspected package is loading/inference; complete matching prior/training implementation not established |
| Code licenses | Root Apache-2.0; `_model/LICENSE` preserves BSD-3-Clause; preprocessing subtree preserves NVIDIA Apache-2.0 notice | Apache-2.0 source |
| Weight licenses | Model card: CC-BY-NC-4.0 | Separate custom Mini and Seldon licenses named by paper; exact gated terms UNKNOWN here |
| Native CPU support versus measured feasibility | Wrapper capability is not a tiny reference measurement | CPU option documented; 27M “Mini” is not the proposed r0 tiny profile |

License evidence: [Lattice root](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/LICENSE),
[nested model notice](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_model/LICENSE),
[preprocessing notice](https://github.com/hachure-ai/Lattice/blob/904290aed3377a3e5d946f865f68f99f4dee5653/src/lattice/_sklearn/lattice_preprocessing/LICENSE),
[weight card](https://huggingface.co/hachure-ai/Lattice),
[Neuralk source license](https://github.com/Neuralk-AI/neuralk_oss/blob/0fc36c9289a8222d3a7507a122265be51403496b/LICENSE).
No upstream code was copied into r0. Availability or permissive code licensing
is not approval to add dependencies, use weights, or copy implementation.

## Implications for the tiny CPU reference

Relative to the [TabICLv2/Kumo brief](../plans/0031-modern-architecture.md), both
belong on the explicit alternatives list. Neither removes the existing gates.

| Research option | Why it is distinct | Decision still required |
| --- | --- | --- |
| Lattice context ECDF plus raw Fourier branch | Rank information complements absolute values; context-derived endpoint behavior is inspectable | Missing values, all-missing context, categorical treatment, internal permutation constraints and cache equivalence |
| Lattice per-query output gate | Modulates output after attention, separately from scalable-softmax query scaling | Keep separate from QASSMax; estimate/measure with matched width and depth |
| Lattice depth attention residuals | Learned combination across layer history rather than only local residual addition | Normalized versus unnormalized aggregation, initialization, storage cost and actual selected configuration |
| Lattice-tiny shape as a reference | Two readouts and two encoder rounds show an author-defined smaller family member | Reducing r0 from four CLS tokens changes row width; name the chosen family/configuration explicitly |
| Seldon missingness-aware grouped encoding | Explicit context imputation and a learned missingness term | Schema-driven types, all-missing fallback, category-code semantics and unknown categories |
| Seldon cached context interface | Context summaries and ICL states are separated from queries in code | Full dependency preprocessing audit and future adversarial chunk/cache verification |

Do not combine all additions into an unnamed hybrid. Keep TabICLv2's three-stage
reference, Kumo's interleaving/scaling choices, and each Lattice/Seldon addition
individually attributable. Preserving an architecture while reducing dimensions
still does not transfer its pretrained performance. The source models use
separate classifier/regressor checkpoints; a shared learned backbone would be
another r0 design choice. Local ten-class heads plus many-class wrappers do not
settle r0's class capacity, and 999-quantile outputs remain substantial in a tiny
head. A smaller quantile grid or scalar point head must be named as an adaptation.

Before implementation, select one complete diagram/configuration, settle declared
class semantics and regression outputs, audit preprocessing/query isolation, and
account for all encoder rounds, depth-history tensors, head parameters and cache
state. Actual CPU timing, RSS and learning quality require separately authorized
implementation and experiments; this note supplies no performance-transfer claim.
