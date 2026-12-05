# Issue 31: earlier row-token candidate (not selected)

Status: PROPOSED — NOT APPROVED. On 2026-12-04 the user chose
“Keep researching; don't implement yet.” Architecture agreement remains pending. This is a concrete r0 design
candidate, not a reconstruction of a named paper model. It implements neither
training (#32) nor architecture comparisons (#35). See the
[prerequisite audit](0031-cpu-learner.md) and
[source review](../research/0031-reference-architecture-sources.md).

The user subsequently preferred a recent-paper architecture, such as TabICLv2.
This row-only candidate is retained as a comparison baseline, **not the current
recommendation**. Continue with the [modern architecture brief](0031-modern-architecture.md).

## Earlier candidate

The earlier proposal was a row-token learner: context-only typed preprocessing, two context
attention blocks, one independent query-to-context attention readout, point
regression, and a fixed classification head masked to the declared classes.
This keeps one query's complete computation small enough to inspect by hand.

The recommended first profile is CPU float32 model arithmetic, float64 context
statistics and regression-unit decoding, hidden width 64, four heads, feature
embedding width 8, feed-forward width 128, GELU, and zero dropout. Initialization
uses an explicitly supplied RNG; module construction must not consume global RNG
state. Normalization is per token, never across queries.

| Limit | Proposed first profile | Behavior beyond it |
| --- | --- | --- |
| Context rows | 1–128 | Explicit error before model allocation |
| Query rows per call | 1–128 | Caller splits queries; outputs must agree with the unsplit admitted call |
| Features | 1–32 | Explicit error; no silent feature selection |
| Declared classes | Binary: exactly 2; multiclass: 3–100 | Explicit error; no class truncation or relabeling |
| Episodes per call | 1, with variable context/query/feature sizes | Multi-episode tensor batching remains a separate explicit increment |
| Categorical vocabulary per feature | 32 retained context categories plus missing/unknown/rare states | Deterministic context-only retention; known omitted categories use rare, unseen query categories use unknown |

These are proposed supported limits, not measurements or paper claims. The
complete issue still requires padded/batched compatibility; single-episode
forward is the first implementation slice, not final batching acceptance.
Numeric preprocessing's exact scale/saturation policy and ordinal/timestamp
bounds require a separate numerical contract before that slice is implemented.

## Why this candidate

| Decision | Recommended first choice | Other explicit choices / implications |
| --- | --- | --- |
| Tokens | One token per row after typed feature encoding | Cell/dual-axis tokens expose cross-feature interactions more directly, but need additional pooling, masks and larger intermediate tensors. Preserve as a #35 alternative. |
| Heads | Shared conditioner, separate point-regression and classification projections | A shared universal head needs a common output interpretation. Separate complete backbones increase parameters and obscure shared computation. |
| Regression | Point value, context target normalization and original-unit inverse | A bar head offers distributional predictions but also needs settled bin mass/density semantics, context-only boundaries, tails and statistic decoding. Preserve as a follow-up alternative, not a hidden capability claim. |
| Classes | Fixed 100-slot head with explicit valid-class mask and external class map | Class prototypes can support wider counts but need absent-context-class semantics; hierarchical/mixed-radix/ECOC methods need their own coding/decoding error analysis. None is automatically covered by a fixed head. |
| Numeric representation | Small learned affine encoding, with typed state indicators | Richer periodic/piecewise/MLP encodings add expressive options. They are conceptual alternatives here until individually implemented and verified. |
| Missing/category states | Separate learned states for missing, unknown, rare and padding | A missing indicator plus numeric zero is cheaper but requires careful prevention of state collisions. Observed zero must remain distinguishable. |
| Query information flow | Each query reads context only | Query-to-query attention and all-rows statistics are transductive alternatives; exclude them from this reference and study explicitly under #35. |

The proposed 100-class cap matches the current linear, fitted-tree and
probability-forest class limits without a hierarchical decoder. It is not a
universal input-contract limit: `PredictorView` has no upper class bound and
some lower-level noise contracts admit up to 1,000 classes. A 64-to-100 projection is only 6,500 parameters including
bias (calculated, not measured). Larger declared vocabularies remain explicitly
unsupported; their dispositions must stay visible in the compatibility inventory.

## One query through the proposed model

Let C be context rows, Q query rows, F features, D=64 and E=8.

```mermaid
flowchart TD
  V[PredictorView: context X and y, query X, schema] --> P[Fit statistics and category maps on context only]
  P --> CX[Context features C × F × E]
  P --> QX[Query features Q × F × E]
  CX --> CR[Pad feature slots; row projection C × D]
  QX --> QR[Pad feature slots; row projection Q × D]
  Y[Context labels C: normalized values or declared class indices] --> CR
  CR --> CT[Two context self-attention blocks: C × D]
  CT --> K[Keys and values from context]
  QR --> A[One query-to-context attention block: Q × D]
  K --> A
  A --> R[Regression projection Q × 1; inverse target units]
  A --> S[Class logits Q × 100; mask then softmax in declared order]
```

Context label embeddings enter context tokens only. Query tokens carry feature
representations and a query-role marker, never placeholder query labels from the
full episode. The public interface accepts `PredictorView`, not `Episode`.
Row identities, feature names, class-provenance strings and generator identities
are metadata; the forward computation must not encode them as predictive values.

For the proposed split computation, attention visibility is:

| Receiver | Context features/labels | Other query features | Query labels |
| --- | --- | --- | --- |
| Context token | Allowed | Absent | Absent |
| Query token | Allowed | Absent | Absent |

A query also retains its own feature representation through its residual path.
Context keys/values and preprocessing are identical when queries are reordered,
duplicated or chunked. No query-dependent normalization or cache is allowed.

At fixed weights in evaluation mode, require context permutation invariance,
query permutation equivariance, duplicate-query equality and query chunking
invariance within declared numerical tolerances. Feature-order invariance and
class-slot permutation equivariance are not promised by this architecture.
External label renaming that preserves class-slot correspondence is a separate
mapping check, not evidence of arbitrary class-slot symmetry.

## Small interface, inspectable implementation

Proposed public surface under `r0.modules.model`:

- A validated configuration and an explicitly initialized tiny learner.
- `forward(PredictorView)` returning query-aligned point values or probabilities,
  declared class order and the regression decoding metadata needed to interpret
  results. Keep tensors usable by later #32 optimization without adding training
  labels or optimizer behavior here.
- An inspection operation using the same computation, with selected intermediate
  tensors, attention visibility, context-only fitted state and fingerprints.
  Inspection must not refit a second implementation or mutate parameters.

Feature packing, masks, category maps, scale handling and head decoding remain
private to this module. Tests and teaching notebooks use the same public interface.
Avoid importing private preprocessing from the comparison module.

## Expected resource shape, not measured performance

Feature storage scales with `(C+Q)FE`; context attention with `C²`, and query
attention with `QC`. There is no `Q²` interaction term. Each attention head uses
D/4=16 channels. At C=Q=128, one four-head context score matrix and one four-head
query score matrix each have 65,536 float32 entries (256 KiB apiece). This counts
score arrays only, not projections, temporary buffers, autograd or process memory.

Parameter count, end-to-end wall time, peak RSS and complete forward artifact sizes
remain NOT_MEASURED until the actual implementation exists. The first measurements
must record dtype, thread count, environment, exact config and weight fingerprint.

## Acceptance slices after agreement

1. Configuration, inference-only input validation, class/output schema and clear
   unsupported-shape errors. No learned-quality claim.
2. Typed context-only preprocessing and packing, with literal missing/zero/padding,
   unknown/rare category and extreme-finite counterexamples.
3. One inspectable context/query attention calculation and the agreed task heads;
   verify permutation/chunking/isolation through the complete pipeline.
4. Exact save/reload of fixed parameters and forward examples for all three tasks.
5. Broad generator-regime matrix, intermediate traces, whole-model diagram,
   exercises, CPU measurements and local/Colab teaching paths. Unrun environments
   remain NOT_RUN; optimization and scientific benefit remain with later tickets.

Agreement on this proposal must be recorded before implementing its architecture.
A request to proceed with investigation is not recorded here as architecture acceptance.
