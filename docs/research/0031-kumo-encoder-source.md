# Issue 31: newer encoder source comparison

Status: research only, 2026-12-04. Source inspected at NVIDIA
`structured-data-models` commit
`8eb475d52b12b24e8db31427916b6ee59f6ba358` (the resolved HEAD during this pass).
This is a repository snapshot, not an asserted paper/checkpoint match. Files were
read through GitHub; no external source was copied into r0, imported or executed.
No dataset, weights, package installation or training was used.

## Why inspect this after TabICLv2

The user prefers an architecture from newer papers or TabICLv2. The
[Kumo Tabular paper](https://arxiv.org/html/2611.23001v1#S2) identifies an evolution
of that family. The code lets us distinguish concrete encoder choices from the
vague prescription to use a newer model. This does not select Kumo over TabICLv2.

## Findings from pinned code

### Cell encoding and missing values

[Kumo CellEmbedding](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/models/kumo/tabular/cell_embedding.py)
computes per-column imputation means from context, uses zero when that context
mean is missing, and records/replays those means through its cache. A separate
linear map of grouped missing flags is added to the value embedding. Missing
therefore differs structurally from an observed value equal to the imputation.

Its [TabFM-derived base encoder](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/models/tabfm/cell_embedding.py)
uses different learned frequencies/projections for numerical and categorical
types. Group shifts are powers of two minus one. When actual column counts are
provided, groups wrap modulo each table's valid column prefix rather than the
batch's padded width. Fourier arguments use float32; source inspection alone
does not prove safety for every finite raw value.

**r0 implication:** context-only imputation and a separate missing flag are a
concrete modern alternative to replacing a missing cell entirely with one vector.
The typed adapter still needs rare/unknown category, ordinal and timestamp policies.
The source's NaN convention must not silently replace r0's public `None` convention.

### Repeated column–row interaction

[RowEmbedding](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/models/kumo/tabular/row_embedding.py)
adds context target embeddings before alternating column and row blocks. Each
column block receives context-prefix keys/values or a recorded cache entry.
CLS states participate in row attention but are split off before the next column
block. Earlier row blocks update all cells and CLS states; the final row block
only needs CLS outputs. Row attention receives valid feature lengths plus the
CLS count. Final normalization precedes flattening CLS states.

**r0 implication:** repeated interaction does not require allowing queries to
communicate. Each pass must maintain context-only column summaries; query rows
can carry their own previous-pass features. A second pass changes the computation,
so it should be a named alternative rather than an accidental implementation detail.

### Normalization and attention scaling

[KumoTabularTransformerBlock](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/models/kumo/tabular/block.py)
applies RMS normalization to projected query/key heads without affine parameters,
with optional RoPE before that normalization. The FFN uses RMSNorm, a two-times
expansion and GELU; its final linear layer is initialized to zero. This differs
from merely shrinking a generic LayerNorm transformer.

The [scaling implementations](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/nn/scaling.py)
distinguish QASSMax, learned per-head logarithmic scaling and gated logarithmic
scaling. Their length input is the effective number of keys. `LogScale` multiplies
queries by a learned head coefficient and `log(max(key_count,1))`. `GatedLogScale`
adds a bounded query-dependent gate. This is not a dependence on the number of
unrelated query rows. The Kumo row encoder uses logarithmic scaling for inducing
aggregation and gated logarithmic scaling for within-row attention.

**Derived edge case:** at one valid key, the logarithmic factor is zero, so that
attention has a single weight of one regardless of score. This is mathematically
well-defined; it does not imply the complete prediction ignores the query, since
the residual and later within-row computation remain. Zero valid context is a
separate invalid-input policy, not solved by clamping the logarithm.

### Row ICL and cache

[ICLBlock](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/sdm/models/kumo/tabular/icl.py)
adds targets only to context rows and passes context-prefix keys/values to each
layer. Optional Test-GQA routes query rows through a subset of cached key/value
heads; context and query updates remain separate. The final head is a two-layer
GELU MLP after RMSNorm. Ragged context lengths are passed into attention.

**r0 implication:** CPU reference simplicity can justify leaving optimized caching
or Test-GQA out of an initial profile, but that is an explicit adaptation. Cached
and uncached parity, including length scaling and dtype, would still need future
execution evidence if caching is offered. These reads did not audit the complete
preprocessing recipe, attention backend, cache lifecycle or public output adapter.

## A useful teaching reference, with narrower coverage

The same snapshot includes an official
[NanoTabICL tutorial](https://github.com/NVIDIA/structured-data-models/blob/8eb475d52b12b24e8db31427916b6ee59f6ba358/docs/source/nanotabicl.md).
It explains induced column attention, four-CLS row compression and row ICL using
a classification example with early/repeated context-label embeddings. It leaves
preprocessing outside the model and omits the leading batch axis for presentation.

This is a useful explanatory source, not a complete solution to #31. It does not
settle r0's three-task outputs, declared absent classes, typed values, ragged masks,
explicit RNG construction, artifact replay or CPU measurements. Its simple scalar
front end is also an adaptation, not a full reconstruction of grouped TabICLv2.
The no-copy rule applies to tutorial code just as it does to production source.

## Dispositions for the architecture brief

| Option | Current disposition | Evidence still needed before an implementation claim |
| --- | --- | --- |
| Staged TabICLv2 column → row → ICL | Primary candidate under research | Selected dimensions, typed/output contracts, complete mask fixtures. |
| Repeated column–row encoder | Explicit newer-paper alternative | Agreed pass count; preserved context-only summaries at every pass. |
| Typed Fourier cell inputs | Explicit representation alternative | Bounds, missing/unknown/category semantics and safe argument arithmetic. |
| Kumo normalization/scaling | Explicit stability alternative | Exact named formula and initialization; independent hand calculation. |
| Test-GQA/cache optimizations | Optional later optimization | CPU benefit measurement and uncached equivalence. |
| NanoTabICL tutorial structure | Teaching reference | Adapted three-task whole-model walkthrough, no copied implementation. |

All runtime, memory, prediction and training conclusions are NOT_RUN or
NOT_MEASURED. A source-level context cutoff is useful evidence, not full-pipeline
isolation certification or a learned-performance result.
