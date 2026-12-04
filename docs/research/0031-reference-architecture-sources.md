# Issue 31: reference architecture source evidence

Date: 2026-12-04. Status: **research complete for this bounded pass; architecture
selection PENDING**. Scope follows [issue 31](https://github.com/Avistian/r0/issues/31)
and [the staged plan](../plans/0031-cpu-learner.md). This is evidence for a decision,
not model implementation, approval of limits, a checkpoint reproduction, or a
performance result. No data downloads, model execution, training or cloud jobs.

## What was actually inspected

Read `AGENTS.md`, `docs/requirements.md`, the staged plan and the live issue body.
Read the primary HTML sources and sections linked below. Mitra-v2 and LimiX v1
URLs were located through the repository's existing versioned research inventory
and then opened directly. Only Curie implementation was inspected: committed
`src/curie/model/model.py` and `src/curie/model/nn_utils.py` using `git show` at
`331e6108a97c89e3144d8d482f9c49ea113144da`, not its mutable working tree.
Other models' released code/checkpoints were **NOT_INSPECTED**. Paper descriptions
are evidence of designs, not verification that released implementations obey them.

A [subsequent released-source audit](0031-query-isolation-source-audit.md) resolves
some UNKNOWN entries below for specific pinned releases. This initial paper/source
pass is retained with its original evidence boundary.

## Source-specific architecture facts

Each row is a deliberately bounded summary; omissions are not claims of absence.

| Source inspected | Representation, labels and information flow | Heads and decision relevance |
| --- | --- | --- |
| [PFN 2112.10510v1, §4, Appendix D.1–D.2](https://arxiv.org/html/2112.10510v1#A4) | Linear feature/label encoders are summed into example tokens; positional encodings are removed. Context tokens communicate with context; queries read context. Appendix D describes independent query predictions. | Binary sigmoid, multiclass softmax, and Riemann regression distributions are explicit alternatives. Distributional prediction entails bin support and density semantics, not just extra logits. The original paper's prose does not fully specify query self-attention; the later TabPFN appendix explicitly clarifies the difference below. |
| [TabPFN v1 2207.01848v6, Appendix E.1–E.2](https://arxiv.org/html/2207.01848v6#A5.SS2) | Context self-attention and query-to-context cross-attention share weights. Its displayed mask removes query self-attention allowed by the earlier PFN implementation; query features still flow through residuals. | This is a useful exact mask reference, not a tiny configuration: E.1 uses 12 layers, width 512, FFN 1024, four heads. It does not settle r0's typed adapter, class cap or regression head. |
| [TabICL v1 2502.05564v1, §§3.1–3.4, 4.3](https://arxiv.org/html/2502.05564v1#S3) | Cell embedding → per-row interaction → row ICL. Column inducing vectors aggregate **training** cells (Eq. 4); all cells read those summaries. The column hypernetwork generates cell-specific affine weights/biases. Four CLS states form a row representation; feature-axis RoPE differentiates columns. Labels enter only at row ICL through one-hot encoding into the row space. Context reads context; queries read context only. | Classification; many-class hierarchical decomposition is a wrapper around bounded-class prediction. Feature shuffling ensembles are not a guarantee of exact feature permutation invariance. This provides a concrete example of keeping query independence through an upstream column encoder, not only the final ICL mask. |
| [TabICLv2 2602.11139v1, §3 and Appendix A.2–A.4](https://arxiv.org/html/2602.11139v1#S3) | Retains cell-to-row compression, but groups columns at offsets (0,1,3), adds context label embeddings before column processing, and uses QASSMax length/query-dependent attention scaling. Labels use learned classification lookups or regression linear maps. Four CLS states again form row embeddings. Final queries attend only to training rows. | Ten-class encoders motivate mixed-radix label views before compression, beyond v1's later hierarchical split. Regression emits 999 quantiles, with separate distribution reconstruction/tail rules. It is not a bar head. Source complexity is O(n² + nm²) for fixed internal dimensions. Exact upstream query-key exclusion in the v2 released code remains UNKNOWN here; Appendix A.2 describes inducing aggregation but this pass did not inspect code. |
| [Mitra v1 2510.21204v1, A.1, B.3.1–B.3.2](https://arxiv.org/html/2510.21204v1#A2.SS3.SSS1) | A.1 defines labeled support plus unlabeled query inputs; it is not the detailed architecture section. B.3.1 describes cell-level row/column attention, 12 layers, width 512, four heads; a separate Mitra 1D uses row attention. Support-only feature quantile/standard normalization and regression min-max normalization are described in B.3.2. | Detailed query visibility and label encoding are UNKNOWN from the inspected v1 sections; do not infer them from the support/query notation. |
| [Mitra-v2 2609.04540v1, §2.1](https://arxiv.org/html/2609.04540v1#S2.SS1) | Element-wise dual-axis Tab2D; scalar embeddings, support labels added to rows, unknown query labels replaced by a learned mask. No positional encoding; the paper reports row/column order invariance. | Task-specific label embeddings/heads and separate classification/regression checkpoints. Ten-class classification plus hierarchy; regression embeds targets into 1,000 bins and predicts bin mass, decoded by a mean. It identifies v1 regression as scalar MSE. Exact row attention visibility remains UNKNOWN in the inspected section; no full-pipeline independence claim is adopted. |
| [LimiX v1 2509.03505v1, §2](https://arxiv.org/html/2509.03505v1#S2) | Cell-level MLP embeddings with LayerNorm/GELU; separate feature/target encoders and low-rank column identifiers (DFE). Twelve blocks, each with two feature-axis and one sample-axis attention passes. | A general masked conditional model, not the same compression pipeline as TabICL. Exact query mask and head decoding are UNKNOWN from this bounded v1 section read. No claim that its feature identities confer arbitrary column-renaming invariance. |
| [LimiX-2 2609.17488v1, §§2–3.1](https://arxiv.org/html/2609.17488v1#S2) | Retains cell states; numeric MLP, shared learned missing vector, DFE, four target slots. Classification labels use a learned table; query targets use MASK. Feature and target paths have separate projections/FFNs. Sample attention lets context read context and queries read only context; §3.1 explicitly excludes context-mediated query exchange. | Task post-adapters; final classification logits and 5,000-bin regression mean; shallow masked-feature head. Its bins replace v1 MSE. More state and pathways than a row learner; useful evidence for distinct missing and target-mask roles, not a mandate to implement masked-feature learning. |
| [TabAbax 2611.00562v1, §3.1](https://arxiv.org/html/2611.00562v1#S3.SS1) | TabICLv2-derived grouping/early targets; learned Fourier scalar encoding and two untied column–row passes before compression. Missing values have a learned embedding. ICL remains 12 layers. | Separate classification/regression pretraining; 999 quantiles and sorting for distribution reconstruction. This is an encoder modification upstream of row ICL, not simply another name for dual-axis full cell attention. Exact implementation masks are UNKNOWN here. |
| [NVIDIA Kumo Tabular 2611.23001v1, §2](https://arxiv.org/html/2611.23001v1#S2) | Grouped typed Fourier cell encoding, missing embeddings, context labels injected into cell tokens. Alternates column/row attention four or six times. Column inducing vectors read training cells only; four CLS tokens compress rows; test rows read training rows. | Model-specific encoder interleaving and Test-GQA variants affect cost/caching. This source concerns NVIDIA Kumo Tabular, not a generic relational Kumo architecture. Regression/head details were not inspected: UNKNOWN in this note. |
| [TabFM 2609.37959v1, §3.1](https://arxiv.org/html/2609.37959v1#S3.SS1) | Grouped numerical/categorical Fourier embeddings; two untied column/row stages. Column summaries use context keys only; feature-axis padding mask excludes unused columns. Feature RoPE; eight CLS states compress rows. Context labels enter row ICL; query target embedding is zero. Its row mask excludes every query key, including self. | A two-layer output head emits class logits or a scalar. Explicit inducing summary masks show how upstream isolation can be specified. Its 24-layer, width-1024 row predictor is far beyond a tiny reference. Published complexity includes column O(T H k d), row O(T H² d), and row-predictor quadratic attention. |

## Curie transfer inspection: reusable ideas and incompatible defaults

Pinned source links:
[model.py](https://github.com/Avistian/curie-llm/blob/331e6108a97c89e3144d8d482f9c49ea113144da/src/curie/model/model.py),
[nn_utils.py](https://github.com/Avistian/curie-llm/blob/331e6108a97c89e3144d8d482f9c49ea113144da/src/curie/model/nn_utils.py).

| Inspected symbol | Transfer finding |
| --- | --- |
| `Linear`, `Embedding`, `RMSNorm`, `SwiGLU`, `TransformerBlock` | Useful conceptual components: projection, lookup, token-wise normalization, gated FFN and pre-norm residual blocks. RMSNorm reduces the last dimension, not the table-row dimension. Repository no-copy policy still applies; no source is copied or imported by this note. |
| `MultiHeadSelfAttention.forward` | Explicit `attn_mask` goes to scaled-dot-product attention with `is_causal=False`; absent it, equal query/key lengths select causal attention. This default is incompatible with context permutation invariance. The explicit Boolean mask contract uses True for allowed edges. |
| `RotaryPositionEmbedding`, `TransformerLM.forward` | LM forward constructs sequential token positions and passes them through blocks. Row positions must not be inherited into a set-of-context-rows contract. Column identities are a separate design decision. |
| KV cache path | Appends previous keys/values for autoregressive generation. Independent table queries require a context-only cache whose identity includes context, schema, preprocessing and weights; appending earlier queries would create an unwanted path. |
| `TransformerLM.forward` / heads | Input is integer vocabulary IDs, output is vocabulary logits (or LM training loss). This is not a typed-table public boundary, a declared-class adapter or an original-unit regression decoder. |
| `nn_utils.softmax`, `cross_entropy_loss` | Explicit max-subtraction patterns illustrate numerical stabilization. They do not handle an all-invalid class mask or establish safety for arbitrary extreme finite features. |

Conclusion from source inspection: inspectable building-block ideas exist, but the
LM wrapper, causal defaults, text positions, vocabulary head and append-only cache
are not a drop-in table learner. CPU runtime and extreme-value behavior were
**NOT_MEASURED**; the source read is not a correctness review of Curie.

## Architecture tradeoffs derived for r0 (not paper claims)

Let B=batch, C=context rows, Q=query rows, N=C+Q, F=features, d=width,
H=heads and k=inducing points. The expressions below count leading attention
arithmetic at fixed layer count; projections/FFNs add roughly O(B N d²) for row
states and O(B N F d²) for cell states. They are symbolic estimates, not timings.

| Candidate | State and attention cost | What it permits / costs |
| --- | --- | --- |
| Direct row token | State B×N×d; context self-attention + independent query cross-attention O(B(C²+QC)d); stored attention scores O(B H(C²+QC)) if materialized | Cheapest transparent reference. A fixed feature-slot projection needs a declared feature cap; feature order is meaningful unless explicitly canonicalized. A row bottleneck can discard useful cell structure. |
| Full dual-axis cell states | State B×N×F×d; O(B[F(C²+QC)+N F²]d) | Preserves per-feature interactions throughout; adds feature-factor context cost and a larger audit surface. This is not unrestricted flat attention over all NF cells, which would cost O(B N² F² d). |
| Induced column encoder → row compression → row ICL | State initially B×N×F×d; approximately O(B[N F k+N F²+C²+QC]d), with width changes accounted separately | Captures column statistics then pays cross-row quadratic cost on compressed rows. Requires isolation of inducing summaries and additional compression/column-identity decisions. |

For illustration only, C=32, Q=8, F=16, H=4, d=32 gives 1,280 allowed
row-attention score entries per head, versus 20,480 for cell-wise cross-row
attention before adding feature attention. These are counts, not a proposed cap
or measured memory. A dense implementation can allocate N² entries despite a
sparse visibility mask; parameter, activation and workspace memory must be
measured separately before claiming a CPU profile.

## Head, encoding and symmetry decisions still needed

These are r0 design analysis, not adopted policies or reconstructed checkpoint recipes.

| Decision | Alternatives and concrete consequence |
| --- | --- |
| Context labels | Scalar class IDs plus linear projection are compact but impose an artificial numeric geometry. One-hot projection/lookup avoids that ordinal geometry but is cap-bound and does not guarantee class-renaming equivariance. Regression needs a continuous target encoder and context-only target transform. |
| Fixed class head | Output B×Q×Kmax, mask undeclared slots before softmax, decode through the declared vocabulary. A declared class absent from context remains valid. Clear tiny implementation, explicit finite cap; no automatic class-renaming invariance. |
| Class prototypes | Pool context representations by class and score queries against them. Can tie semantics to context membership; absent classes need an explicit fallback representation/prior. A zero-context prototype cannot simply be omitted. This is a separate r0 candidate, not claimed as a recipe in the papers above. |
| Hierarchical classes | Repeated bounded-class subproblems; path probabilities and class partition policy become part of the prediction contract. More inference and error propagation; preserves a small local head. |
| Mixed-radix / ECOC | Multiple code views, reconstruction and invalid-code normalization. More forwards and a coding policy; digit/error-correcting views are not interchangeable algorithms. Exact codebook, collisions, decoding and absent-class handling remain PENDING for any r0 variant. |
| Task heads | Shared backbone plus separate regression/classification heads keeps output meanings explicit; binary can use the same masked two-class head. A shared output bank requires task-specific slicing/interpretation. Separate backbones multiply parameters and reduce shared inspection, and belong in later comparison unless agreed here. |
| Point regression | One scalar in normalized target units, then inverse transform. Simple, inspectable; cannot claim calibrated uncertainty. Constant targets need an explicit zero-scale policy. |
| Bar regression | Bins predict probability mass; density within a finite bin is mass divided by width. Need boundaries, overflow/tails, finite moments, expectation/quantiles, and context-only calibration. Uniform finite bins cannot silently cover every extreme target. |
| Quantile regression | Different parameterization from bars. Needs monotonicity correction and tail reconstruction before claiming a full distribution. A point summary alone avoids neither these semantics nor calibration work when distributional output is advertised. |
| Numeric/missing representation | Linear values plus flags is easiest to inspect; MLP/Fourier encodings increase expressivity and cost. A learned missing vector and an observed-zero vector must remain distinguishable; padding must be excluded structurally. Unknown categorical values are not missing values. Apply validity masks before arithmetic and define finite-extreme handling, constant/all-missing columns and unknown-category policy explicitly. |
| Independent queries | All preprocessing statistics, category maps, context encoders and caches depend on context/schema only. Each query may use its own features; queries cannot update shared context. A final attention mask alone does not establish this property. |
| Permutations | No row position encoding plus context-only symmetric operations can support context permutation invariance. Feature order and class renaming need separate contracts. Neither ensembling nor arbitrary external-label decoding proves exact equivariance. |

A candidate decision brief can now choose a small design and explicit limits with
these tradeoffs visible. This note does not choose hidden width/depth, caps,
activation, class mapping policy, regression output or normalization. All remain
**PENDING agreement**. Full-pipeline isolation fixtures, fixed-parameter worked
examples, actual CPU time/memory and local/Colab runs remain **NOT_RUN**. Learned
context use and predictive quality remain #32/#35/#36, not a conclusion of this
source inspection.
