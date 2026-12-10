# Issue 31: accepted r0 TabICLv2-derived reference

Accepted defaults: 2026-12-10. Implementation is clean-room PyTorch. The historical
[design comparison](../plans/0031-modern-architecture.md),
[source audit](../research/0031-reference-architecture-sources.md),
[query-isolation audit](../research/0031-query-isolation-source-audit.md),
[output audit](../research/0031-tabicl2-output-contracts.md) and
[typed numerical review](../research/0031-typed-numerical-contracts.md) remain the
source evidence. Curie attention, normalization and FFN source was inspected at
`331e6108a97c89e3144d8d482f9c49ea113144da`; its causal text positions are unsuitable
for exchangeable context rows. No upstream code or pretrained weights are copied.

The [selected-option overlay](0031-selected-options.csv) records implemented choices
without rewriting the historical 38-option research ledger. Alternatives remain
PENDING for #35; VERIFIED here means bounded local CPU forward/replay evidence.

## Selected public contract

`TinyLearner(config, rng=explicit_cpu_generator)` is a torch module. `forward`
accepts only `PredictorView`, with optional `InputMask`. It returns differentiable
raw head outputs, query IDs, declared classes and decoded predictions. Full
`Episode`, query targets, generator identity and mechanism internals are excluded.
Use `model.to(device)` for device placement; reference weights stay float32.
Construction and loading do not consume global RNG. Embedding/CLS/inducing weights
use independent normal draws with standard deviation 0.02; affine weights use
standard deviation 1/sqrt(input width), zero biases. LayerNorm starts at unit scale
and zero bias with epsilon 1e-5. There is no dropout.

`forward_batch` accepts a nonempty ragged sequence, processing episodes separately
with shared weights. This bounds memory and keeps statistics isolated; it does not
claim vectorized GPU throughput. `InputMask` uses True for retained context/query/
feature entries, False for padding or exclusions. Masked slots are removed before
statistics, grouping and arithmetic. Returned IDs correspond to retained queries;
all-excluded axes and mismatched masks fail explicitly. Missing cells use `None`
and remain inside the table. Nonfinite raw floats are rejected by PredictorView.

`inspect` requires eval mode and returns the same predictions plus full attention
weights, projected Q/K/V and readouts, cells, row embeddings, head inputs/weights,
class mask and visibility. `save_inspection` writes input, masks, preprocessing,
outputs, tensor archive, config, weights, environment, hashes and parameter count.
`replay_inspection` verifies hashes, reloads without training, and compares outputs
with rtol 1e-5 / atol 1e-6. `save_learner`/`load_learner` use JSON and NPZ with no
pickle. These are inference bundles, not resumable training checkpoints.

## Profiles and explicit adaptations

| Quantity | Teaching | Initial Colab candidate |
| --- | --- | --- |
| Maximum context/query/features | 8 / 4 / 4 | 128 / 32 / 32 |
| Cell width / inducing states | 16 / 4 | 32 / 16 |
| CLS / row width | 4 / 64 | 4 / 128 |
| Cell / ICL heads | 2 / 4 | 4 / 4 |
| Column / row / ICL blocks | 1 / 1 / 1 | 2 / 2 / 2 |
| Classes / retained categories per feature | 32 / 32 | 32 / 32 |
| FFN / activation | 2× width / GELU | 2× width / GELU |

Caps are configurable with hard allocation ceilings validated before weight
allocation. They are supported shapes, not promises of latency or memory. CPU
measurements identify the profile and process-wide peak RSS. The Colab profile's
training speed and optimizer memory remain NOT_MEASURED.

Cells have typed value, type, state and learned column-slot embeddings. Concatenate
cyclic feature groups at offsets (0,1,3), then project to cell width. Grouping uses
retained features only; with one/two features indices intentionally repeat.
Inject context targets before column attention and again before row ICL. Inducing
summaries read context cells only; every cell reads its column summaries. Within
row attention joins four learned CLS states to the feature cells. Concatenating
the four CLS outputs gives the row token. Every ICL receiver reads context tokens
only, including context receivers. Residuals retain the query's own features.

Selected deviations from released TabICLv2: standard sqrt(head-width) softmax
instead of QASSMax; direct typed-cell residual cross-attention instead of the
upstream scalar hypernetwork; learned column-slot embeddings instead of RoPE;
fixed declared-class early/late embeddings instead of mixed radix/hierarchy;
shared backbone across tasks; 19 quantiles instead of 999. These simplify a
transparent reference and are recorded as r0 choices, not source-faithful details.
No claim of upstream checkpoint weight compatibility or published accuracy.

Attention score counts per block are proportional to
`Hc*F*(K*C + (C+Q)*K)`, `Hc*(C+Q)*(F+4)^2`, and `Hi*(C+Q)*C`.
Projection, FFN, autograd and diagnostic storage are additional. Inspection saves
more tensors than an ordinary forward pass. No query-row positional embeddings
are used. Context permutations, query permutations/duplication/chunking and
padding isolation are required within tolerance. Feature permutation and arbitrary
class-slot permutation invariance are **not** guaranteed. External class renaming
preserves predictions only when class-slot correspondence is preserved.

## Typed preprocessing and outputs

- Continuous/count/binary values: context mean and population standard deviation,
  computed after magnitude rescaling with stable summation. No automatic log transform.
- Ordinals: declared schema rank, then context scaling. Equal spacing is an r0 assumption.
- Timestamps: subtract the minimum observed context timestamp before float conversion;
  integer nanosecond differences remain exact before scaling. Units remain in the schema.
- Constants: scale 1. All-missing numerical context: location 0, scale 1, plus a separate
  observed-with-no-context-statistics state. No query-fitted fallback.
- Numerical feature values outside normalized ±10,000 saturate independently per row;
  affected row IDs and threshold are saved. This deliberately loses extreme magnitude
  information. Unsupported float64 conversion raises, never silently drops a task.
- Categories: most frequent context categories, lexical tie break; separate unknown,
  rare-seen and missing codes. Missing, observed zero and padding are distinct.
- Regression: context-only target location/scale; raw 19 standardized quantiles,
  inverse scaling in float64, ascending sort for inspection/decoding, median as point.
  Raw quantiles stay differentiable for #32 pinball loss. No density, tails, mean,
  variance or calibration claim. An untrained constant-target task need not predict
  its constant. Nonfinite inverse results fail and remain in the failure record.
- Classification: a shared 32-logit head for binary/multiclass, masked to the declared
  vocabulary, then softmax. Absent classes remain valid; one-class contexts are accepted.
  Counts above the configured cap fail. `raw` includes all cap logits; `values` contains
  only valid classes in original declared order.

## Alternatives retained for #35

| Choice | Selected | Alternative and tradeoff |
| --- | --- | --- |
| Row-only vs cell/row | Three-stage cell/row | Row-only is cheaper but omits learned column summaries |
| Task weights | Shared backbone, typed heads | Separate backbones avoid sharing interference at higher memory |
| Regression | Quantiles and median | Point-only is simpler; bar heads require bins/density/tails |
| Classes | Fixed declared slots | Prototypes adapt to observed classes but need absent-class policy; hierarchy/radix/ECOC add decoding machinery |
| Numeric representation | Linear | MLP/piecewise/Fourier add capacity and precision/extrapolation choices |
| Missing representation | Learned state plus recorded mask | Indicator-only is simpler; imputation alone conflates missing and observed |
| Query flow | Independent | Transductive comparisons must be separate experiments |

## Verification and delivery

See [the walkthrough](../learn/0031-forward-pass.md) for runnable commands, a
whole-model diagram, exercises and actual saved examples. Public-boundary tests
cover isolation, class schema, mask packing, exact integer centering, numerical
edges, independent scalar attention/head arithmetic and reload integrity. A finite
generator matrix records both successes and rejected numerical regimes; it is not
proof of exhaustive generator coverage or learned context use.

#32 owns training updates, loss/task scheduling and optimizer/RNG recovery. #34 owns
run accounting; #35/#36 own architecture/quality comparisons. Hosted Colab execution
is separate from local notebook execution and must remain NOT_RUN until observed.
