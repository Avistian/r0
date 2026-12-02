# Explicit source-quality policies

`SourceQualityPolicy`, `assess_source_quality` and `quality_decision` expose
opt-in, inspectable structural and OOB gates. Valid weak or degenerate tasks
remain generatable when this policy is not requested. An accepted gate is not
proof of usefulness, difficulty or downstream training improvement.

## Source scope

- **K1.boundary.09:** [Kumo A.6](https://arxiv.org/html/2611.23001v1#A1.SS6)
  discloses constant-column removal, context/query class matching, regression
  variation, 25 ExtraTrees of depth six with OOB error against a mean/one-hot
  baseline, learnability filtering for the first five attempts, and a 100-attempt
  ceiling. Easy means **MSE <= 0.05 × baseline MSE**, not an RMSE ratio. Stage1
  rejects easy candidates; stages2/3 retain half. Zero-based attempts0..4 are
  eligible. These named decision rules are implemented; the existing pinned
  TabICL retry's different eligibility and RMSE rules are unchanged.
- **OP.observation.53:** [OmniPrior](https://arxiv.org/html/2605.18971v1)
  describes near-constant removal and rejection for too few active columns,
  collapsed/severely imbalanced context classes and degenerate regression
  variation. Its numeric thresholds are undisclosed. The caller chooses
  `constant_tolerance`, `minimum_active_features`,
  `minimum_context_class_fraction`, and `minimum_regression_std` explicitly.
- **A1.boundary.02:** [Attic](https://arxiv.org/html/2611.00562v1) describes a final
  signal check without specifying its metric or threshold. The available r0
  binding uses the retained OOB diagnostic; this is an authored implementation,
  not recovery of a private source filter.

Reliability is **r0's existing 200-resample bootstrap at p < 0.05**, with fixed
bootstrap seed0 and forest random_state1. This exact reliability procedure is
not claimed as Kumo/A1's undisclosed law. Binary one-hot reduction, float32
backend target arithmetic and sklearn1.9.1 are inherited explicit backend
qualifications. The entire table is used for this source-selection diagnostic;
it is not a context-only learner evaluation or an evaluation-set score.

## Contract

The array API requires finite float64 inputs, float64 regression or int64
classification targets, and explicit context/query indices partitioning all
rows. Active columns have range strictly greater than the authored tolerance.
Regression standard deviation must be strictly greater than the chosen bound
in both splits. Class fractions refer to occupied context classes; optional
class matching compares occupied sets, not requested vocabulary size.

Cheap structural checks precede any fit. `SourceQualityResult` retains selected
column indices, the reason, and the complete frozen OOB filter when eligible.
Replay validates frozen tree routing, bootstrap bags, OOB predictions and
statistics without fitting. `quality_decision` is independently callable with
literal MSE/p-value/retention-coin inputs; malformed/nonfinite controls refuse.

The array API does not silently draw another task. The separate generation
wrapper binds attempted candidates, identities, retry caps and saved/online
custody. Full source-mixture assembly, undisclosed reliability laws and
scientific benefit remain separate acceptance questions.

## Evidence

`tests/priors/test_source_quality.py` checks all three stages at attempts0..5,
exact MSE0.05 and coin0.5 boundaries, a control just above the easy boundary,
OP structural reasons/selected columns, and public frozen signal replay with
the fitting backend faulted. These are scoped equation and API checks, not a
large-corpus quality result.

Independent read-only review found that direct `np.std` overflow could accept a
finite constant1e308 target on unfiltered attempt5. The retained RED case asserts
`regression-variation` and originally received `accepted`. The corrected
scale-normalized comparison rejects it and accepts the contrasting finite
+/-1e308 varying control without floating-point overflow. The eleven focused
core/lifecycle cases then pass. This defect and correction do not establish
broader source or statistical acceptance.
