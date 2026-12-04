# Finite direct-forest structural diversity report

The declared 48-task portfolio completed **48 VERIFIED, zero FAILED, zero PENDING**.
It contains 144 trees across requested maximum depths 0/1/3, terminal probabilities
0/0.7, scalar regression/three-class outputs and four construction seeds per cell.
Each forest has three trees and 128 matched Gaussian rows with 96 context rows.
All rows are used for generator diagnostics, not learner selection or fitting.
The profile is explicitly `r0-extension-v1`; these are authored controls, not
claimed Mitra source sampling laws.

The report supplies the missing structural accounting alongside the separate
[90-cell fitted compatibility matrix](https://github.com/Avistian/r0/blob/e79809c/docs/issue-29-backend-compatibility.md),
[#143/#145/#148 extreme cards](https://github.com/Avistian/r0/pull/148), and
cross-family reports owned by #30. The linked compatibility document arrives in
#157; this script itself runs on the main implementation baseline.

## What the numbers mean

- Requested depth and stopping law are retained before sampling. Realized depth,
  leaf count, split-feature counts and full paths are computed by independent
  scalar traversal of the saved mechanism, then compared with the public inspector.
- Leaf/path entropy is empirical Shannon entropy in bits over the 128 rows.
  A deterministic tree has one unique path per leaf, so these two values coincide.
  Empty leaves remain in the leaf-count table. The packet contains **96 empty
  leaves**, not redraws to improve apparent occupancy.
- For each split with a reaching row, copy that row and change only its split
  coordinate to the adjacent float64 values below/above its threshold. Both
  probes must still reach that split. Splits without a reaching row or invalidated
  by an ancestor constraint stay in explicit denominator states. Of **216 requested
  split probes, 181 were eligible and all 181 crossed leaves**. This is controlled
  boundary sensitivity, not a population-wide frequency of naturally adjacent rows.
- Per-member output equality and mechanism/probe signatures are retained.
  Regression uses Pearson correlation, null for constants; classification uses
  label disagreement, never numeric correlation of arbitrary labels. Finite-probe
  equality does not prove mathematical function identity.
- Literal scalar means and smallest-label vote counts independently reconstruct
  outputs. Every task archive regenerates exact inputs and targets. Construction,
  task generation, report/evaluation and archive phases have separate CPU timings;
  fitting is NOT_APPLICABLE here. These are tiny local diagnostics, not throughput.

## Inspect and reproduce

[Manifest](examples/tree-diversity/manifest.json) freezes every requested ID.
[Summary](examples/tree-diversity/summary.json) retains marginal/joint depth ×
stopping × output strata, requested/verified counts, source and driver hashes,
environment, leaf counts and boundary denominators. Per-tree measurements are
[regression/stop 0](examples/tree-diversity/regression-stop0.0-trees.csv),
[regression/stop 0.7](examples/tree-diversity/regression-stop0.7-trees.csv),
[classification/stop 0](examples/tree-diversity/classification-stop0.0-trees.csv),
[classification/stop 0.7](examples/tree-diversity/classification-stop0.7-trees.csv).
Paired outputs have separate [regression](examples/tree-diversity/regression-pairs.csv)
and [classification](examples/tree-diversity/classification-pairs.csv) rows.

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/tree_diversity/run.py \
  --out /tmp/tree-diversity-new
```

The fresh directory retains construction draws, full row/path arrays, threshold
probe inputs/paths, archives and file hashes for manual inspection. Each requested
case starts PENDING and ends VERIFIED or FAILED; there are no retries. The retained
local packet is `/tmp/issue29-tree-diversity-final`. Two focused tests reconstruct
balanced occupancy, one empty leaf, constant entropy, known unequal entropy and
threshold crossing from fixed hand-checkable stumps.

The initial authoring attempt used the source prose profile with unsupported
zero minimum depth. It retained 16 successes and 32 explicit admission failures;
[the rejection receipt](examples/tree-diversity/rejected-v1.json) preserves that
history. The corrected frozen portfolio explicitly declares an extension rather
than weakening source admission or silently falling back. This is a corpus
configuration correction, not a generator defect.

This completes a finite report for the declared direct portfolio. It does not
establish every parameter combination, source-law equivalence, or structural
occupancy distributions for soft/model-leaf/oblivious/fitted portfolios. Their
operation-level evidence and explicit exclusions remain separate. No downstream
benefit follows from generator diagnostics.
