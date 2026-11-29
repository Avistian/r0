# Issue 30 generator implementation progress

The full issue remains open. These are component-level implementation records,
not acceptance of the complete observation or mixture portfolio. UI/explorer
presentation belongs to #126; generator algorithms and headless evidence stay here.
The [completion audit](generator-completion-audit.md) distinguishes current gaps
from superseded component notes.

| Requirement | Current component and remaining work |
| --- | --- |
| O30-01 Typed observations | `TrainingFeature` now transports continuous/count/binary/categorical/ordinal columns, including singleton categories and declared ordinal order. Explicit cutpoint-based binary/categorical/ordinal maps and scaled count rounding now compose after measurements and before masking; receipts retain original schema and raw-value binding. Sampled/fitted maps and shared preferences remain open. |
| O30-02 Marginals/measurements | [Support-only moments and clipping](issue-30-support-moments.md) now precede optional quantile maps with replayed fits and query-invariance checks. The separately named [exponential heteroscedastic law](issue-30-exponential-noise.md) composes after support preprocessing without changing the earlier linear-amplitude noise law. An ordered measurement kernel now implements affine/power/log/bounded/periodic/exponential maps, clipping/rounding, Gaussian/shared/heteroscedastic/Student noise and additive outliers. API/CLI integration now retains a v2 receipt and replays measurements before masking against privileged raw inputs. Typed cutpoint/count encodings now integrate with original-schema restoration. Context-fitted rank/uniform/normal quantile maps now retain v4 calibration receipts. Linear mixing now supports fixed-width projections and redundancy, with nuisance columns composed from existing stages. Sparse authored quadratic products/squares now add nonlinear cross-column interactions. [Poisson and negative-binomial count draws](issue-30-count-observations.md) now compose with typed count encoding, masking and archive replay using explicit r0 exponential rate links. [Bounded/heavy-tail maps](issue-30-marginal-observations.md) add sigmoid, conditional Beta, Pareto inverse-CDF and Kumaraswamy CDF with explicit domains and source-adaptation labels. Sampled interaction/projection/rate hyperpriors and further fitted/measurement families remain open. |
| O30-03 Missingness | `TrainingTask.missing_mask` and archive transport now preserve explicit missing cells for all feature kinds. A bounded MCAR/MAR/self-target-latent MNAR/row/block kernel now retains probabilities, value binding and RNG snapshots. Single-stage CPU observation tasks now retain privileged raw inputs/drivers and verify mask replay on archive loading. CLI/guarded requests now apply masks after source generation and validate observation receipts on resume. Whole-column dropout, shared rectangular blocks and ordered monotone dropout now also preserve draw receipts and archive replay. Authored own/other-column tail and category censoring now retain explicit predicates, schema checks and conditional probabilities with archive replay. [Observed-support imputation](issue-30-imputation.md) now provides mean, median, constant, sampled-support and Gaussian fills after masking, with original-mask custody and replay. Sampled censoring/imputation hyperpriors, automatic latent-driver extraction, stronger latent provenance and indicator policies remain open. |
| O30-04 Targets/difficulty | Additional Gaussian/Laplace/Student target noise and uniform-replacement/symmetric-flip/asymmetric-transition label corruption now retain pre-corruption targets/probabilities in privileged truth, with v5 replay and unchanged mask streams. Explicit deterministic regression maps now compose before target noise with original-unit/value custody and v6 replay; see [target transforms](issue-30-target-transforms.md). [Support-only target normalization](issue-30-support-targets.md) now retains fitted moments and composes with post-maps/noise and imputation. [Explicit target mixtures](issue-30-target-mixtures.md) now compose Gaussian/Laplace/Student-t/point components with normalization and archive replay. Further fitted transforms, conditional/sampled noise and the complete class-frequency/difficulty inventory remain open. |
| O30-05 Shapes/regimes | Existing bounded task sizes are reusable; [Query-only affine shifts](issue-30-query-shifts.md) now support raw, support-scaled and support-centered coordinates with replayed support calibration. [Shared latent confounding](issue-30-latent-confounding.md) now adds one or multiple support-normalized factors to selected continuous features and regression targets, with joint replay and optional support-scaled effects. Observation-regime hyperpriors, shared preferences and rare-regime sampling remain open. |
| O30-06 Composition | Ordered numerical measurements followed by one mask are now integrated with replay and continuous-column schema checks. Explicit typed conversions now run between measurements and masking with replayed output schemas. Context-fitted quantile maps now precede measurements; linear-mix stages compose inside the ordered measurement pipeline. Arbitrary stage interleaving, broader compatibility/exclusion rules and measured joint coverage remain open. |
| M30-01 Outer mixtures | Exact quotas, rare minimums, hierarchical allocations and task/row/query reports exist. [Sampled Gamma-normalized mixtures](issue-30-sampled-mixtures.md) add retained random weights and exact quotas. [Cost-aware allocation](issue-30-cost-aware-allocation.md) adds explicit estimated-compute shares, floors and API/CLI resume. Correlated outer-preference laws, measured compute denominators and complete acceptance/consumption accounting remain open. These are across-task policies, separate from within-table ensembles. |
| M30-02 Curricula/adaptation | [Predetermined curricula](issue-30-curricula.md) and [adaptive accepted-coverage](issue-30-adaptive-coverage.md) now have saved state, API/CLI, global-ID rounds, replay and resume. Adaptation uses sealed synthetic terminal counts, exploration, smoothing, step/update/proposal caps and source verification. Difficulty, complementarity and measured-cost feedback candidates remain open; no downstream benefit is established. |
| M30-03 Rejection/accounting | Shard/campaign inspection now distinguishes admissions, committed/pending IDs, unresolved/recovered failures and incomplete archives. Recorded failure events now distinguish source/observation/producer/validation stages, with typed joint-resource and finite-moment reasons and explicit unclassified legacy events. Complete kernel reason coverage, finer stages, transformation/rejection/queue/consumption accounting remain open; external consumption depends on #33. |
| M30-04 Diversity | Declared marginal/joint quotas, exact observed-task duplicate indexing, and [bounded near-duplicate audits](issue-30-near-duplicates.md) exist. Near-duplicate compatibility requires matching schema/shape/row ordering; it does not establish mechanism equivalence or broad functional diversity. Measured regime-property coverage, correlations and equal-task/equal-compute opportunity-cost comparisons remain open; downstream benefit depends on #36. |

## Typed and missing-cell transport

Count columns store nonnegative integer-valued numbers, decoded as integers.
Ordinal columns store vocabulary indices and preserve their declared order in
`Episode.features`. Categorical/ordinal vocabularies may contain a single category;
constant columns are not repaired. Binary columns keep their two-label encoding.

`TrainingTask.missing_mask` is an optional boolean tensor with exactly the input
shape and device. When supplied, it must identify exactly the input NaNs, and all
unmasked cells must be finite. A finite sentinel cannot masquerade as a missing
cell. Masked category/count values are excluded from code/value validation; all
present values still obey their declared types. Episode conversion maps missing
cells to `None` and never passes NaN through the immutable episode contract.

Archives store context/query mask arrays alongside the corresponding predictor
inputs. Loading requires both arrays with matching boolean shapes and validates
them against reassembled inputs. Masks describe the observed missingness pattern;
they do not contain latent mask-generation drivers. With no mask, the existing
archive field layout is unchanged. Existing schema records retain the same two
fields (`kind`, `vocabulary`); older archives do not need a new schema flag.

Focused checks cover count/ordinal/singleton-category values, exact missing masks,
archive reopening, episode values/order and invalid counts/codes. Native-variable
and existing archive regressions are also run. The later observation integrations retain transformation identity, raw-value custody
and replay. This still does not claim that a trained model handles missingness.

[Initial missingness laws and integration limits](issue-30-missingness.md).

[Measurement laws and integration limits](issue-30-measurements.md).

[Context-fitted quantiles](issue-30-quantile-maps.md), [coverage plans and outcomes](issue-30-coverage-plans.md), and [observed-content audit](issue-30-content-audit.md).
