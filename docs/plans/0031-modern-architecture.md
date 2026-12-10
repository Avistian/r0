# Issue 31: TabICLv2 and newer encoder candidates

Current decision: the user accepted the TabICLv2-derived defaults on 2026-12-10.
See [the accepted contract](../specs/0031-learner.md). The research statuses below
are retained as historical evidence, not the current implementation decision.

Start with the [architecture picture gallery](0031-architecture-gallery.md) for
a side-by-side candidate comparison and a shared information-flow diagram.

Status: RESEARCH ONLY, architecture NOT APPROVED. On 2026-12-04 the user asked
to keep researching without implementation, then expressed a preference for
newer-paper architectures, such as TabICLv2. This replaces the earlier row-only
candidate as the direction of investigation. It does not settle limits or heads.

## Research recommendation

Use the **TabICLv2 architecture family as the reference to investigate**, with
newer pre-compression encoders as explicit alternatives. A small CPU configuration
should reduce dimensions while retaining the stages that make the model a member
of that family. Removing column interaction entirely would be a different model.
Published accuracy does not establish accuracy for a smaller, untrained r0 model.

The [source evidence](../research/0031-reference-architecture-sources.md) covers
the broader shortlist. Primary references for this narrower comparison are
[TabICLv2](https://arxiv.org/html/2602.11139v1#S3),
[TabAbax](https://arxiv.org/html/2611.00562v1#S3.SS1), and
[NVIDIA Kumo Tabular](https://arxiv.org/html/2611.23001v1#S2).

| Candidate | Distinctive source structure | r0 decision implication |
| --- | --- | --- |
| TabICLv2 | Grouped inputs and early context labels; induced column encoding, row interaction with four CLS states, then row ICL. Quantile regression and bounded local class heads with many-class machinery. | Best starting point for the requested family. Preserve the three stages; inspect grouping, labels, QASSMax and output semantics individually. |
| TabAbax | Fourier scalar encoding and two untied column–row passes before compression. | A concrete encoder alternative. Compare at matched dimensions; adding a second pass and richer inputs together would confound attribution. |
| NVIDIA Kumo Tabular | Typed Fourier encoding, four/six interleaved column–row stages, context-only inducing summaries, revised scaling, optional Test-GQA. | A newer comparator for encoder interaction and stability. More stages and GQA are separate decisions, not necessary consequences of choosing a modern design. |
| Lattice / Lattice-tiny | Value and context-rank inputs, interleaved encoding, gated ICL outputs and attention over residual depth sources. | Adds distinct representation, attention and residual choices to the shortlist. The published tiny model is not automatically an inexpensive hand-inspection profile. |
| Seldon-Mini / Seldon | Interleaved column–row encoding and row ICL in the November 2026 family. | Compare the disclosed open-weight models. Seldon+ is a separate API-only classifier whose undisclosed architecture cannot anchor a faithful local implementation. |

These are architectural descriptions, not an endorsement of cross-paper benchmark
rankings. Model size, prior, training budget, ensembles and evaluation differ.

## Whole-model structure to preserve in a CPU study

Let N=C+Q, F=feature groups, d=cell width, k=inducing states, s=CLS states,
and w=s*d unless an explicit row projection is chosen.

```mermaid
flowchart TD
  V[PredictorView and declared feature schema] --> P[Context-fitted typed preprocessing]
  P --> E[Grouped cell embeddings: N x F x d]
  Y[Context labels only] --> E
  E --> I[Per-group inducing summaries: F x k x d; read C context rows only]
  I --> B[Each cell reads its group summaries]
  E --> B
  B --> R[Within-row attention across F cells and s CLS states]
  R --> X[Optional additional column-row stages; retain context-only summaries]
  X --> C[Concatenate s CLS states: N x w]
  Y --> C
  C --> T[Row ICL: context reads context; each query reads context]
  T --> H[Task-specific class or regression output and original-unit decoding]
```

This is an r0 comparison schematic. The optional repeated stage denotes an
alternative configuration; it is not part of a claim to reproduce TabICLv2.
Masks, feature grouping and regression/classification adapters must be explicit.

## Scaling versus changing the architecture

| Change under consideration | Classification | What must remain visible |
| --- | --- | --- |
| Reduce d, k, depth and admitted C/Q/F | Capacity/configuration reduction | Actual dimensions, divisibility, parameter count and CPU measurements. No inheritance of checkpoint performance. |
| Keep four CLS states while reducing d | Capacity reduction | Row width remains 4d; attention-head compatibility must hold at both cell and row widths. |
| Replace column encoder with a flat row projection | Different architecture | Retain only as the earlier row baseline; do not describe it as a tiny TabICLv2. |
| Replace quantiles with one scalar | Different output model | Point-only contract, changed training objective, no distributional claims. |
| Replace the local class head and many-class scheme with 100 logits | Different class representation | Both early target embeddings and late decoding change. Merely resizing the final layer is insufficient. |
| Add Fourier values or another column–row pass | Encoder alternative | Independent option IDs and matched-size comparisons later under #35. |
| Remove query contributions from context statistics and summaries | Required r0 information-flow contract | Verify the full pipeline, including fallback handling and caches; paper intent alone is insufficient. |
| Share regression/classification backbone parameters | Task-sharing alternative | Shared code need not mean shared weights. Choose explicitly; do not infer from matching diagrams. |

## Candidate CPU profiles for estimation, not selection

The following are proposed accounting examples, not measured supported profiles.
Both keep four CLS states and the column/row/ICL sequence. They do not select a
head, normalization or feature vocabulary policy.

| Quantity | Hand-inspection profile | Small CPU profile |
| --- | --- | --- |
| C / Q / F | 8 / 4 / 4 | 64 / 32 / 16 |
| Cell width d / inducing states k | 16 / 4 | 32 / 16 |
| CLS states s / row width w | 4 / 64 | 4 / 128 |
| Cell heads / row-ICL heads | 2 / 4 | 4 / 4 |
| Column blocks / row blocks / ICL blocks | 1 / 1 / 1 | 2 / 2 / 2 |

For one induced column block, materialized scores contain approximately
`Hc*F*(k*C + N*k)` entries: summaries read context, then all cells read summaries.
One full within-row attention block contains `Hc*N*(F+s)^2` entries. One split
row-ICL block contains `Hi*(C*C + Q*C)` entries. These are score-array counts;
FFNs, projections, normalization, saved activations and allocator overhead are
additional. Implementation choices may allocate larger dense masks/tensors.

For the small example these counts are 163,840, 153,600 and 24,576 respectively.
At float32 they occupy 640, 600 and 96 KiB for one such score array. This is not
peak RSS or complete inference memory. Increasing encoder passes multiplies work
and may alter cache/chunking strategy even when asymptotic complexity is unchanged.

A two-layer output MLP with dimensions `w → 2w → O`, including biases, has
`2w² + 2w + 2wO + O` parameters. At w=128, this is 33,281 for one scalar,
35,594 for ten class logits, 58,724 for 100 logits, and 289,767 for 999 quantiles.
The 999-output head alone stores about 1,132 KiB of float32 weights. These exact
arithmetic counts exclude normalization and the backbone. A faithful quantile
head is a material part of a tiny model, not just a negligible final projection.
Reducing its quantile count would be another named adaptation.

## Research gates before implementation

1. Trace pinned released source from preprocessing through column summaries,
   row encoding, ICL masks and cache reuse. Record paper/code discrepancies.
2. Settle typed encoding: categorical IDs are not naturally metric values;
   periodic numeric encodings do not by themselves define unknown categories,
   missing values, padding, ordinal spacing or timestamp precision.
3. Decide whether regression preserves a quantile output, and whether the public
   API returns only a point summary or an actual reconstructed distribution.
4. Decide class capacity at both early target embedding and final prediction.
   Preserve declared classes absent from context; distinguish this from fitting
   a vocabulary using only observed context labels.
5. Estimate a full named configuration, then measure it after implementation is
   authorized. Do not select CPU caps from partial attention-array estimates.
6. Publish one coherent architecture choice and its adaptations. Keep alternatives
   separately identified, without combining them into an unnamed hybrid by default.

Further source evidence: [newer Kumo encoder](../research/0031-kumo-encoder-source.md).

No learner code, model weights, training runs or new dependencies are introduced.
The current preference identifies a family to research, not a fully agreed design.

The [output-source audit](../research/0031-tabicl2-output-contracts.md) identifies
an essential r0 adaptation: observed-label vocabulary inference cannot preserve
schema-declared classes absent from context. Both early target encodings and late
class outputs need the declared schema. For regression, reducing quantile count
also changes default grid endpoints; retaining only point summaries would not
establish distributional equivalence. These choices remain open.

## Lattice and Seldon follow-up

The requested [Lattice/Seldon source review](../research/0031-lattice-seldon.md)
extends the comparison without selecting another architecture. Lattice provides
three individually inspectable alternatives: context-relative ECDF feature ranks,
a query-conditioned gate on the attention **output**, and learned mixing across
**depth**. These differ from attention-logit scaling and attention across rows.
They now have separate IDs in the [option ledger](../research/0031-option-ledger.csv).

For r0, the rank channel must fit only context and preserve its tie/extrapolation
rules. It complements raw values rather than proving that rank-only inputs retain
all predictive information. Depth mixing adds intermediate-state storage even
when it does not add query-to-query attention. Their benefit in a reduced CPU
configuration remains NOT_MEASURED.

Seldon's disclosed interleaved family is another relevant modern comparator;
its availability does not resolve r0's absent-class, typed-input or output-unit
contracts. Model sizes and reported benchmark results are not selection criteria
without matching compute and evaluation. No weights, dependencies or model code
are introduced by this follow-up.
