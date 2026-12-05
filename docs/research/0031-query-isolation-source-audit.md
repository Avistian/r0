# Issue 31: released-source query-isolation audit

Date: 2026-12-04. **Research only; no architecture adoption or implementation.**
This follows [the architecture source note](0031-reference-architecture-sources.md)
and resolves several paper-only mask questions with pinned source inspection.
No model, checkpoint, dependency installation, dataset, training or cloud execution
was used. All numerical execution is **NOT_RUN**. This is a bounded static trace, not an
end-to-end certification; external source was read, not copied into r0.

A later [standalone normalizer probe](0031-typed-numerical-contracts.md#executed-normalizer-counterexample-batch-fallback-can-affect-another-row)
reproduces a real dependency-level overflow and changed clipping output. No full
upstream model was executed; the source trace below retains that boundary.

## Revision and evidence boundary

| Scope | Pinned source | What this identifies |
| --- | --- | --- |
| TabICL v1-family release | [soda-inria/tabicl v0.1.4](https://github.com/soda-inria/tabicl/tree/1badfa744f3098926acae9fabf63e0cec5dd7237), `1badfa744f3098926acae9fabf63e0cec5dd7237` | Released v1-family implementation. Its README defaults to the v1.1 May checkpoint; **not** a claim that this is the exact original February paper implementation or checkpoint. |
| TabICLv2 release | [soda-inria/tabicl v2.0.0](https://github.com/soda-inria/tabicl/tree/f719c886a586ed4a29236345e319ac1ea596c478), `f719c886a586ed4a29236345e319ac1ea596c478` | README identifies the official v2 implementation and February 2026 classification/regression checkpoints. Later tags exist; this audit does not describe their changes. |
| LimiX-2 partial scout | [limix-ldm/LimiX](https://github.com/limix-ldm/LimiX/tree/2fb28fb727859f3f3e558e6632c068491e9097b8), `2fb28fb727859f3f3e558e6632c068491e9097b8` | Official project linked by the [LimiX-2 paper](https://arxiv.org/html/2609.17488v1); inspected selected `v2_0` paths. |
| TabFM partial scout | [google-research/tabfm](https://github.com/google-research/tabfm/tree/dc64ff2caf6c01685fb94fee0e10175615c74628), `dc64ff2caf6c01685fb94fee0e10175615c74628` | Official Google Research project, located through the [first-party announcement](https://research.google/blog/introducing-tabfm-a-zero-shot-foundation-model-for-tabular-data/). Selected PyTorch backend and shared wrapper paths only; JAX not audited. |

`CODE FACT` identifies inspected source; `STATIC INFERENCE` identifies a derived
consequence under stated assumptions; `UNKNOWN` marks gaps.

## TabICL: trace from estimator to prediction

### Fit and preprocessing

**CODE FACT:** Both inspected classifiers fit label and feature transformations
on their fit inputs, then fit an ensemble/preprocessing generator. Prediction
calls the fitted feature transformer and ensemble transformation; it does not
normally refit statistics on query rows. In v2, `EnsembleGenerator.fit` fits
`UniqueFeatureFilter` and each preprocessing pipeline on its training input;
`transform(mode="both")` joins cached transformed context with transformed
queries. Cache mode uses `mode="test"`, while cache construction uses `mode="train"`.
Sources: [v1 classifier, fit/predict](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/sklearn/classifier.py#L327),
[v1 preprocessing](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/sklearn/preprocessing.py#L893),
[v2 classifier](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/classifier.py#L389),
[v2 ensemble generator](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/preprocessing.py#L984).

**Important exception — CODE FACT, numerical manifestation NOT_RUN:** Both
`PreprocessingPipeline.transform` implementations catch `ValueError` from the
normalizer on the entire query matrix. On error they clip the entire matrix to
training min/max, then retry. Thus an error caused by query B can change the
transformation selected for extrapolating query A. The normal route is
context-fitted, but the exceptional route contains a batch-wide decision.
A genuine numerical trigger and changed prediction were **NOT_RUN**; behavior
of specific sklearn versions remains UNKNOWN.
Sources: [v1 fallback](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/sklearn/preprocessing.py#L648),
[v2 fallback](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/preprocessing.py#L711).

### Column summaries and early labels

**CODE FACT:** In v1, `TabICL._inference_forward` obtains the context length from
`y_train.shape[1]` and normally passes it to `ColEmbedding`. Each induced attention
block constructs inducing summaries from the context prefix only, then all rows
read those summaries. The affine cell embedding is pointwise after that summary.
Sources: [v1 entry](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/model/tabicl.py#L192),
[v1 column encoder](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/model/embedding.py#L118),
[v1 inducing attention](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/model/layers.py#L537).

**CODE FACT:** V2's `_compute_embeddings` adds target encodings only to the
context prefix. Its many-class mixed-radix route changes context labels for each
view, then averages embeddings. Every normal call passes the same context length
to `SetTransformer`; `InducedSelfAttentionBlock` restricts the first attention's
keys/values to that prefix. This resolves the earlier note's uncertainty about
**this released v2 normal column path**.
Sources: [v2 column/target path](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/embedding.py#L338),
[v2 inducing block](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/layers.py#L622),
[v2 stack](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/encoders.py#L308).

**Explicit transductive option — CODE FACT:** Both model APIs expose
`embed_with_test=False`. Setting it to true passes no context cutoff to the
column encoder; inducing summaries then include query rows. A final context-only
ICL mask cannot undo this earlier query exchange. The inspected sklearn
classifier call sites do not enable the option.
Sources: [v1 option routing](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/model/tabicl.py#L248),
[v2 option routing](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/embedding.py#L370),
[v2 estimator call](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/classifier.py#L539).

### Row interaction, final mask and length dependence

**CODE FACT:** V2 row interaction treats rows as batch dimensions and features as
the attended sequence; CLS aggregation and feature RoPE operate within each row.
ICL adds labels to context representations and passes the context length through
the encoder. Each block slices its keys/values to that prefix. This excludes
query keys even for context queries and excludes query self-attention; residuals
retain each query's own input. In v1, integer `attn_mask=train_size` instead
selects separate context self-attention and query-to-context attention calls.
Sources: [v2 row interaction](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/interaction.py#L109),
[v2 label injection](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/learning.py#L239),
[v2 key selection](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/layers.py#L430),
[v1 final attention](https://github.com/soda-inria/tabicl/blob/1badfa744f3098926acae9fabf63e0cec5dd7237/src/tabicl/model/attention.py#L162).

**CODE FACT:** V2 QASSMax receives `k.size(-2)` as its length, and its query gate
is an MLP applied independently to each query vector. Normal column aggregation
and ICL therefore scale using context-key length, not query count. Changing the
number of query rows does not directly change this scaling. With
`embed_with_test=True`, column keys include queries, changing both their contents
and their count. Sources: [attention scaling caller](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/attention.py#L87),
[QASSMax implementation](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/ssmax.py#L169).

### Caches and what “batching” means

**CODE FACT:** V2 estimator caches are built from transformed context. Column
caches hold inducing-summary K/V; ICL caches hold context K/V. Decode projects
query Q and reads cached K/V without appending queries. Representation-cache
mode stores label-augmented context rows; many-class caching is rejected.
Sources: [cache construction](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/classifier.py#L505),
[column cache](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/layers.py#L683),
[encoder cache](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/encoders.py#L147),
[cache routing](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/tabicl.py#L696).

**CODE FACT:** Estimator batching splits ensemble members, not query sequences.
V2's inference manager splits leading batch dimensions; CPU bypasses automatic
batching. Query count affects memory estimates and GPU scheduling, not default
key selection. [Manager source](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/inference.py#L1020).

**STATIC INFERENCE:** Default uncached attention paths, and the inspected v2
cache paths, have the intended context-only mathematical dependency graph for
fixed transformed inputs and valid sentinels. This does **not** establish full
estimator chunking invariance: preprocessing fallback, low-level cache helper
slicing/merging, many-class hierarchy details, external sklearn/PyTorch kernels,
GPU retries/offload and regression decoding were not exhaustively audited.
No v1 persistent cache path was identified in the inspected tree/call sites.

## Optional scouts: limited conclusions

### LimiX-2

**CODE FACT:** `call_sequence_attention` supplies all rows as queries and only
`x[:, :eval_pos]` as keys/values. Its Q/K scaling caller uses key length. The
helper drops `feature_mask` for this path, so sample isolation is not proof of
padding correctness. Sources: [sample attention](https://github.com/limix-ldm/LimiX/blob/2fb28fb727859f3f3e558e6632c068491e9097b8/ldm_limix/model/v2_0/layer.py#L1110),
[key-length scaling](https://github.com/limix-ldm/LimiX/blob/2fb28fb727859f3f3e558e6632c068491e9097b8/ldm_limix/model/v2_0/layer.py#L243).

**CODE FACT:** Selected preprocessing helpers fit feature validity, category
encoders and distribution rebalancing on the context prefix. However, optional
one-hot size fallback counts the entire transformed matrix and reverts to raw X
at 1,000,000 elements. The helper default enables it; inspected default
classification one-hot entries explicitly disable it. This is a configurable
query-count dependency, not a default-model failure.
Sources: [preprocessing helper](https://github.com/limix-ldm/LimiX/blob/2fb28fb727859f3f3e558e6632c068491e9097b8/ldm_limix/inference/v2_0/preprocess.py#L1384),
[default config](https://github.com/limix-ldm/LimiX/blob/2fb28fb727859f3f3e558e6632c068491e9097b8/ldm_limix/config/cls_default_noretrieval_v2.json#L89).

**UNKNOWN:** Full predictor orchestration, all feature-view/fingerprint/SVD and
resource fallback routes, in-model input normalization, label injection, decoupled
feature attention, cache validity and query splitting were not fully traced.
The large predictor and feature-attention files were scouted, not audited in full.
Do not upgrade the paper's independence claim into a whole-estimator guarantee.

### TabFM PyTorch

**CODE FACT:** `CellEmbedder` adds labels only where row index is below context
length. Both column stages mask inducing aggregation to context rows; row
interaction reshapes rows into the batch axis and supports row chunking. ICL
likewise masks keys by context length. Prefill stores column hidden summaries and
ICL layer caches; decode uses unlabeled query placeholders and reads those caches.
It pads queries to multiples of 128 and truncates output back to original length.
Attention scaling inspected here is learned per-dimension scaling, not an explicit
query-count multiplier. Sources: [cell labels](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/pytorch/model.py#L404),
[column mask](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/pytorch/model.py#L447),
[row chunking](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/pytorch/model.py#L516),
[ICL and cache](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/pytorch/model.py#L645),
[prefill/decode](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/pytorch/model.py#L744).

**CODE FACT:** The shared preprocessing pipeline contains the same whole-matrix
normalizer-error clipping fallback described for TabICL. `_transform_features`
can call it on joined context/query data when applying category permutations.
Normal fit-versus-transform separation therefore does not remove the need to
inspect exceptional behavior. Sources: [fallback](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/classifier_and_regressor.py#L1000),
[category-permutation branch](https://github.com/google-research/tabfm/blob/dc64ff2caf6c01685fb94fee0e10175615c74628/tabfm/src/classifier_and_regressor.py#L1710).

**UNKNOWN:** Full estimator fit/calibration, JAX, backend equivalence, cache
quantization error and numerical chunking equality. Cache helper completeness and paper/checkpoint equivalence remain UNKNOWN.

## Implications for a tiny TabICLv2-like candidate

**r0 proposal only:** Preserve grouped cells/early context labels → inducing
column blocks → row CLS compression → context-only ICL. Reduce widths, block
counts, heads and inducing count with head divisibility intact. Removing grouping,
early labels, QASSMax or the column stage is an ablation; point regression is an
output adaptation. Declared absent classes, typed masks and cache identities need
r0-specific contracts. No capacity reduction implies retained predictive quality.

## Concrete r0 counterexample fixtures to retain later

These are proposed non-executable fixture specifications, not tests or delivered
model evidence. Inspect intermediate representations as well as predictions;
degenerate weights could otherwise hide a dependency.

| Fixture | Construction and expected observation at fixed parameters |
| --- | --- |
| Query companion | Context numeric feature `[0, 2]`, anchor query `1`; compare alone with companions `1000`, `-1000`, and 30 duplicates. Context statistics/column summaries and anchor representation must remain equal within declared tolerance. An all-row normalizer or inducing summary should visibly fail the deliberately unsafe control. |
| Indirect context contamination | Same table; save every context layer state with and without companion queries. A mask allowing context to read queries can leak indirectly on the second layer even if queries never read query keys directly. |
| Query-count temperature | Hold context and anchor fixed; add 1, 2, 8, 32 duplicate queries. Save attention key count, scaling factor and anchor attention weights. A factor based on C+Q must be detected even when added queries are excluded as values. |
| Exceptional preprocessing | Fit a normalizer on context; retain anchor A outside context range but transformable alone. Add B that triggers the selected normalizer's documented failure. Compare A's transformed values alone/batched. A controlled failing-transform fixture can expose batch-wide fallback mechanics; a genuine numerical trigger must be retained separately and never fabricated. |
| Resource threshold | Hold context and encoded width fixed and add query copies across a declared size threshold. Inspect whether feature reduction, one-hot fallback or ensemble membership changes. For the LimiX helper, 100 encoded columns and total rows 9,999 versus 10,000 straddle its 1,000,000-element boundary when that option is enabled. No large fixture was generated here. |
| Chunk/cache | Compare `[A,B,C]` with `[A] + [B,C]` and `[C,A] + [B]`, cached/uncached, under fixed dtype/threads/eval mode. Cache content must stay unchanged after query calls. Change context labels or schema with identical shapes: a cache must be rebuilt or rejected, not silently reused by shape alone. |
| Padding and sentinel | Append masked rows/features containing extreme values; predictions and context summaries must stay fixed. Separately test observed zero, missing, unknown, and an observed value matching any numeric sentinel. Padding must not be inferred from coincidental observed values. |

Default TabICL context-key selection is confirmed in the inspected paths.
Exceptional preprocessing and optional modes prevent a whole-pipeline guarantee.
r0 fixtures and acceptance remain **PENDING**; execution is **NOT_RUN**.

## Narrow v2.2.1 follow-up

At latest inspected tag `5cbfd7911897f727e858bafab0ebc4eca513a97c`, the
whole-query normalizer-error clipping fallback **remains**; a genuine numerical
trigger is still NOT_RUN. `embed_with_test=True` still removes the column cutoff.
Normal inducing aggregation and `MultiheadAttentionBlock` still slice keys to
context. This checks only these paths, not all newer estimator/cache behavior.
Sources: [transform fallback](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_sklearn/preprocessing.py#L719),
[column option](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_model/embedding.py#L340),
[inducing keys](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_model/layers.py#L625),
[attention keys](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_model/layers.py#L432).
