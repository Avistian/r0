# Finite P1/M2 categorical bindings

These public bindings close component assembly for `P1.boundary.02–05` and
`M2.selection.05`, while retaining explicit choices where the papers do not
specify distributions. They do not claim a full P1/M2 generator or trained-model
reproduction.

## P1 target intervals

`PaperClassBoundaryRecipe(base, classes, replacement, fit_scope)` wraps an
unobserved regression source. Following [P1 section 4.5](https://arxiv.org/html/2207.01848v6),
it samples `classes - 1` actual continuous-target rows, counts strict boundary
exceedances, and permutes the declared class labels. The class count is explicit;
the paper's unspecified `p(Nc)` is not invented. Replacement is explicit. Population
fit uses the complete generated table; context fit is an explicitly named r0
adaptation. Duplicate boundaries and absent classes remain valid and retain the
full vocabulary. There is no I1 reversal, normalization, balanced-binary override
or occupied-class collapse.

The original regression source, continuous targets, sampled row IDs, boundaries
and permutation remain in the mechanism receipt. Output scores encode realized
class labels; conditional probabilities are `None`, since one-hot realized labels
are not a posterior. Public generation, saved/online transport, decoding and row
inspection use the same binding. Changing only a population-fit context split
preserves the source population identity.

## P1/M2 features

`PaperCategorizationPlan` runs through `PaperCategorizationObservationStage` in
an ordered observation request. For P1, the table gate is 0.2; the paper reports
20% categorical probability, and the original
[released converter](https://huggingface.co/spaces/TabPFN/TabPFNPrediction/blob/cc56a6c12c3153c962c3ebd7ac39999be5e1d48e/TabPFN/priors/flexible_categorical.py)
places that probability around table conversion. A caller-specified fraction
interval supplies a uniform fraction and independent inclusion draws over eligible
columns. The count catalog and shuffle-fraction interval are explicit authored
controls, not asserted original implementation defaults. Each selected column
samples `K - 1` actual feature rows, applies strict interval boundaries, and may
permute its full `K`-label vocabulary.

For [M2 section 2.3](https://arxiv.org/html/2609.04540v1), the declared selected
columns are converted in every table: the plan requires fraction `(1, 1)` and
uses gate probability 1. Its count/threshold/shuffle laws remain explicit authored
choices. Numeric binning primitives are shared with the existing strict-boundary
kernel; no unrelated source preprocessing is imported.

Both profiles require continuous eligible columns and explicit population/context
fit and replacement policies. Context calibration never reads query feature values;
population calibration is transductive synthetic generation, not preprocessing
fit on downstream test labels. All fitting rows and decisions are retained.
Changed inputs clear the observed conditional probabilities; original source
probabilities remain in observation truth. Resource admission precedes random
draws. No fallback, reroll or forced category occupancy is performed.

## Finite independent evidence

The [manifest](research/paper-categorical-bindings/manifest.json) was frozen before
execution. Twelve P1 tasks combine a frozen authored dense tanh network, four-class target
conversion and the categorical feature stage; twelve M2 tasks apply the stage
to actual Mitra decision-tree classification populations with continuous source
features. These tiny source profiles are explicitly authored; neither substitutes
for the complete paper mixture. The retained fixture binds actual network/tree families.
All 24 completed, with zero failures/pending. Scalar reconstructions of target
intervals and feature intervals have zero mismatches; saved/online records match,
ordered-observation replay validates, and resume attempts zero tasks.

The P1 gate applied in two of twelve tasks; all twelve M2 tasks applied their
selected-column conversion. This is a finite realized count, not a measured
asymptotic gate rate. Unselected P1 tasks were retained. Raw inputs, observed
inputs/targets and fit receipts are in individual `*-task-*.json` files beside the
[summary](research/paper-categorical-bindings/summary.json). Reconstruct with
`scripts/verify_paper_categorical_bindings.py --out NEW_DIRECTORY`.

These are authored finite configurations with retained source qualifications.
Training and downstream benefit remain `NOT_RUN` / `NOT_MEASURED`.
