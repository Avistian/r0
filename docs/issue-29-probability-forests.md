# Standalone probability-leaf forests

`generation.ProbabilityForestRecipe` adds a public standalone classifier with
2–100 declared classes. It reuses `DirectForestRecipe` mixed-feature populations
and recursive split traversal. `priors.generate_task`, ordinary run JSON/CLI,
archives, resume and headless `explain_generation` support the request.

This is an explicit r0 portfolio extension, not a claim that a particular paper
uses these leaf priors or pooling weights. Existing hard-label recursive forests
and score ensembles retain their separate semantics.

## Leaves and outputs

`ProbabilityLeafPrior(classes, family, parameters, scale=1)` supports:

- `dirichlet`: independent Gamma draws with positive per-class concentrations,
  normalized once per leaf. Underflow to all-zero or nonfinite draws fails without
  retry; extreme concentration is not silently clipped.
- `logistic-normal`: per-class location plus `scale * N(0,1)`, followed by a stable
  softmax. The scalar scale is nonnegative; this is not a correlated-logit prior.
- `one-hot`: one categorical class per leaf using the declared class probabilities.
- `fixed`: the same authored probability vector at every leaf, including exact zeros.

Every leaf is realized, including unvisited leaves. Vocabulary does not shrink
when classes are absent from the generated rows. For a frozen forest, all rows
share the sampled trees and leaves. The existing `fresh-forest-per-row` lifecycle
instead assigns each original row its own forest and leaf draws; row permutation
cannot relabel that ownership.

The routing-only `structure.plan` must use scalar zero-valued regression leaves
(`leaf_mean=(0,)`, `leaf_scale=(0,)`). The retained structural sampler still consumes
its documented draws; the scalar placeholders are not classification scores.
Actual probability leaves live in the separate retained leaf receipt. Sampling
uses separate identity-keyed streams for features/routing, probability leaves,
class emission and context/query splitting.

## Reduction and emission are separate choices

Nonnegative tree weights are normalized with overflow-resistant scaling. Zero
weights exclude a member's contribution. All sampled leaves still undergo validation.

| Reduction | Meaning |
| --- | --- |
| `probability-mean` | Weighted arithmetic mean of leaf distributions. |
| `log-probability-mean` | Weighted geometric pool, normalized across classes. Exact zeros stay zero; empty common support fails rather than inventing a fallback distribution. |
| `hard-vote` | Each tree first chooses its largest leaf probability, then weighted one-hot votes form a distribution. |

`emission="sample"` uses a retained uniform draw and inverse CDF from the final
distribution. `emission="argmax"` chooses its largest value. Tree and final argmax
ties use the smallest class index. A hard-vote distribution followed by stochastic
emission is distinct from majority-vote emission; choose argmax for the latter.
Saved `scores` and `probabilities` both contain the final class distribution, not
logits or hard class codes. Labels are native integer class values.

## Custody, limits and coverage

The archive retains realized structure/feature receipts, every leaf probability,
leaf RNG snapshots and raw draws, and label-emission draws. Loading reconstructs
all arrays and metadata from the request and exact source identity. Observation
layers can be applied and restored through the existing shared pipeline.
Headless inspection shows each tree's selected leaf distribution and path, the
pooled probabilities and labels, with original row order preserved.

Combined geometry, working-array and raw-draw bounds apply before construction.
Generation is CPU-only. Coverage's independent-source guard admits nondegenerate
Dirichlet, logistic-normal and one-hot priors; fixed distributions and zero-scale
logistic normals do not qualify merely because task IDs differ.

The example uses four independently sampled requests, not a throughput benchmark:

```bash
uv run r0 generate --config configs/generation/probability-forest-cpu.json --out /tmp/r0-probability-forests
```

Repeat the command to resume. This does not close every T29-04/05 requirement:
correlated probability leaves, shared fitting populations, broader split-family
compositions, explicit label-corruption portfolios, and a complete probability
campaign/evidence census still require their own implementation or reconciliation.
