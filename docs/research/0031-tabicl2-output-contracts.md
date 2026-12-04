# Issue 31: TabICLv2 output and label contracts

Date: 2026-12-04. **Research only; decisions PENDING.** No implementation, imports,
checkpoints, model execution or training. All examples are analytical, not run.

Main source pin: [TabICL v2.0.0, f719c886a586ed4a29236345e319ac1ea596c478](https://github.com/soda-inria/tabicl/tree/f719c886a586ed4a29236345e319ac1ea596c478).
A narrow moments/unit-conversion follow-up inspected [v2.2.1, 5cbfd7911897f727e858bafab0ebc4eca513a97c](https://github.com/soda-inria/tabicl/tree/5cbfd7911897f727e858bafab0ebc4eca513a97c),
the latest tag returned during inspection. Other v2.2.1 behavior is not covered.
Its paths changed from `model/`, `sklearn/` to `_model/`, `_sklearn/`.

r0 [`PredictorView`](../../src/r0/modules/episodes/__init__.py), inspected at
`cbe42cd2bf013d40dd083036f548602bc5793d23`, carries declared classes separately
from observed context labels and excludes query targets.

## Classification mappings

### External vocabulary and bounded label encoders

**Source facts:** `TabICLClassifier.fit` fits sklearn `LabelEncoder` on y alone,
then derives `classes_` and class count from those observed labels. Its public fit
API has no separate declared-class vocabulary. Early column target encoding and
late ICL target encoding use separate `OneHotAndLinear` modules for classification;
the latter performs one-hot conversion followed by a learned affine projection.
Regression uses separate continuous linear target encoders. Sources:
[classifier fit](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/classifier.py#L450),
[early encoder](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/embedding.py#L168),
[late encoder](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/learning.py#L108),
[one-hot projection](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/layers.py#L55).

**Source facts:** Standard classification determines output width from
`len(unique(y_train[0]))` and slices the decoder's first columns to that width.
Inference requires the same observed class count in every table of the model
batch. A one-class context therefore yields one retained logit and probability 1
when softmax is applied; it does not preserve a declared binary/multiclass schema.
Source: [`_predict_standard` and `_inference_forward`](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/learning.py#L277).

**Derived mismatch:** With declared classes `(A,B,C)` and context containing only
A and C, the estimator learns a two-class vocabulary. B has no output slot. Feeding
declared indices 0 and 2 directly into the lower-level model does not repair this:
the standard output keeps two leading logits, indices 0 and 1, dropping index 2.
Thus bypassing the estimator is not enough. For hypothetical equal logits over
three valid declared classes, r0 would return `(1/3,1/3,1/3)`; normalizing just the
two observed classes gives `(1/2,1/2)` and changes the problem. These numbers
illustrate masking semantics, not a trained model's predictions.

### Early mixed-radix encoding

**Source facts:** In `ColEmbedding._compute_embeddings`, class count is inferred
as `max(y_train)+1`; when it exceeds `max_classes`, the code constructs balanced
bases. With K=max_classes it starts with D=ceil(log(C)/log(K)), then a repeated
base ceil(C^(1/D)) capped by K, increasing bases if needed to cover C. Each class
index is decomposed into digits using integer division/modulus. For each digit,
its bounded label encoding is added only to context cells; the column transformer
runs independently for that digit. **The resulting embeddings are averaged.**
This is not multiplication of digit probabilities into a class posterior.
Source: [`_compute_mixed_radix_bases`, `_extract_mixed_radix_digit`, `_compute_embeddings`](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/embedding.py#L244).

**Derived example:** C=16 and K=10 give bases (4,4). Class 13 has digits (3,1).
Its context target participates once through digit-3 embeddings and once through
digit-1 embeddings; the column representations are averaged. One digit alone
cannot distinguish all classes. Early code construction must use the declared
vocabulary size if r0 retains absent classes, not the maximum observed index.

### Late hierarchical probabilities

**Source facts:** `_fit_node` builds its class set from unique context labels.
An internal node splits ordered classes into balanced contiguous groups, with
number of groups min(ceil(C/K),K); each child receives only its group's context
rows. Leaves reindex their observed classes locally. `_predict_hierarchical`
combines leaf probabilities with the product of group probabilities along the
path and maps them back to global observed-class positions. Row representations
are reused; early mixed-radix embeddings and late hierarchy are separate stages.
Sources: [hierarchy construction](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/learning.py#L116),
[hierarchy decoding](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/learning.py#L334).

**Derived example:** For 16 observed classes and K=10, the root forms two groups
of eight. Class 13 is local class 5 in group 1. If its group's probability is 0.6
and its leaf conditional probability is 0.25, the class probability is 0.15.
This multiplication occurs in the late hierarchy, not the early radix stage.
Absent classes need an empty-support policy; fabricated labeled context rows
would change the inference problem.

Many-class cache requests are rejected. The classifier undoes member class
shuffles and defaults to averaging logits before temperature softmax. This is
not probability averaging or exact class-renaming equivariance.
Sources: [cache rejection](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/classifier.py#L456),
[ensemble decoding](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/classifier.py#L719).

## Regression output semantics

### Target scaling and output grid

**Source facts:** The regressor first converts context y to float32, fits
`StandardScaler` on those targets, and passes scaled context labels to its
ensemble generator. Features have their own fitted preprocessing. There is no
query-target input. With `max_classes=0`, the model emits `num_quantiles` values;
the default is 999. `QuantileToDistribution` constructs default levels
α_i=i/(M+1), i=1,…,M, hence 0.001,…,0.999 for M=999. Sources:
[target normalization](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/regressor.py#L327),
[head construction](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/tabicl.py#L188),
[grid construction](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L1514).

The [paper §3](https://arxiv.org/html/2602.11139v1#S3) describes pinball training;
training/checkpoint provenance was not audited.
Reducing M changes both output capacity and the default grid's tail coverage:
M=19 yields levels 0.05,…,0.95, not a coarse grid still ending at 0.001/0.999.
Preserving endpoint coverage with fewer knots would require an explicit custom
grid and corresponding objective/decoder adaptation, not merely shrinking width.

### Crossing correction and reconstruction

**Source facts:** Default crossing correction sorts predictions along the
quantile axis. Optional cumulative maximum and isotonic regression are available.
Reconstruction uses a piecewise-linear quantile function between knots and
exponential tails by default. Sorting does not change arithmetic mean or variance
of the knot values; it does change which value is associated with each quantile
level. Sources: [crossing methods](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L248),
[spline setup](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L544).

**Derived example:** Raw values `(0,2,1)` at ascending levels become `(0,1,2)`
under sorting, `(0,2,2)` under cumulative maximum, or `(0,1.5,1.5)` under equal-weight
least-squares isotonic correction. These are different policies. r0 should retain
raw and corrected arrays in inspection artifacts and declare its policy.

**Source facts:** Tail fitting uses up to 20 outer knots on each side, limited to
floor(M/4). It regresses left knot values against log(α), and right values against
log(1−α), then takes absolute slopes and clamps tail scales to [0.01,100]. Tail
quantiles match the boundary knot. ICDF evaluation clamps probability arguments
away from 0/1 at tolerance 1e−6. Analytical moments integrate the exponential-tail
formula rather than the numerically clamped endpoint evaluation. Optional GPD
branches exist but were not fully audited. Sources:
[tail fitting](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L284),
[tail setup/ICDF](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L609).

**Tiny-model trap, derived from source:** M>0 is accepted by model construction,
but M=1,…,3 gives zero tail-fit points; M=4,…,7 gives only one point and no
identifiable slope. Do not infer that every positive quantile count supports the
same distribution decoder. M≥8 permits at least two tail-fit points, but is not
an approved r0 lower bound or evidence of useful tail estimation. Either qualify
small-M behavior or define a different bounded decoder explicitly.

### Three distinct “mean” and “variance” contracts

| Quantity | Inspected source behavior / mathematical meaning |
| --- | --- |
| Public model `predict_stats(..., "mean")` | Arithmetic average of corrected quantile values. It does **not** call `dist.mean()`. |
| `QuantileDistribution.mean()` | Integral of piecewise-linear quantiles plus analytical tail integrals. |
| Estimator mean | Inverse-transform each member's point output and average members. No distribution-mixture reconstruction occurs. |
| Public model `predict_stats(..., "variance")` | `raw_quantiles.var(dim=-1)`, spread of knot values. It does **not** call `dist.variance()`. |
| Distribution variance | Analytical second moment minus squared distribution mean, with nonnegative clamp in the exponential branch. |
| Estimator variance | Member-wise conversion/averaging; historical unit conversion issue discussed below. Averaging member variances alone is not total variance of a probability mixture. |

Sources: [v2.0.0 model statistics](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/tabicl.py#L558),
[distribution mean](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L1341),
[distribution variance](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L1400),
[estimator aggregation](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/regressor.py#L710).
The [PyTorch variance documentation](https://docs.pytorch.org/docs/2.15/generated/torch.var.html)
describes default correction=1; this is a dependency API fact, not a recorded
runtime version for the unexecuted checkpoint.

For exponential tails with boundary levels a,b, knot values q_i and tail scales
β_L,β_R, the source's distribution mean is

`a(q_1−β_L) + Σ_i [(α_(i+1)−α_i)(q_i+q_(i+1))/2] + (1−b)(q_M+β_R)`.

**Analytical illustration, not upstream fitted parameters:** Let levels be
(0.25,0.5,0.75), values (0,1,4), and supplied tail scales (0.5,2). The arithmetic
knot average is 5/3. The distribution integral is
`−0.125 + 0.125 + 0.625 + 1.5 = 2.125`.
Tail parameters here are supplied by hand; the upstream M=3 estimator is not valid.

### Original units and a historical source defect

For z=(y−μ)/s with s>0, means/medians/quantiles transform as μ+s·value;
variance transforms as s²·variance; density transforms by division by s.
A standard deviation transforms by s. These are mathematical unit conversions,
not model-quality claims.

**Historical source defect, v2.0.0:** `TabICLRegressor.predict` applies
`StandardScaler.inverse_transform` to every two-dimensional statistic array,
explicitly including variance. That adds μ and multiplies by s instead of s².
For μ=10, s=2 and normalized variance 3, it would return 16 instead of the
unit-consistent 12. This is a static algebraic counterexample; no model executed.
Source: [v2.0.0 conversion](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/sklearn/regressor.py#L717).

**Fixed in inspected v2.2.1:** The current-tag wrapper explicitly multiplies
variance by `scale_[0]**2` and reserves affine inverse transformation for location
statistics. Both cached and uncached model statistic methods still take the
mean/variance of quantile values rather than the reconstructed distribution's
moments. Thus do not describe the old unit-conversion defect as current, and do
not confuse its fix with a change of variance definition.
Sources: [v2.2.1 conversion](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_sklearn/regressor.py#L739),
[v2.2.1 uncached statistics](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_model/tabicl.py#L587),
[v2.2.1 cached statistics](https://github.com/soda-inria/tabicl/blob/5cbfd7911897f727e858bafab0ebc4eca513a97c/src/tabicl/_model/tabicl.py#L887).

### Constants, duplicate knots and ensembles

The [StandardScaler API](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html)
uses context mean and population variance; a zero-variance feature gets scale 1.
Consequently constant context targets c become zero, but inverse decoding a
nonzero normalized prediction a gives c+a. Constant context does not structurally
force the model prediction to c. This is a decoder fact, not a recommendation to
force constants or a claim that a trained model fails there.

**Source/derived caveat:** Duplicate knots leave flat quantile intervals. Such an
interval corresponds mathematically to point mass, not an ordinary smooth density.
The implementation uses interval selection, denominator clamps, and clamps ICDF
derivatives to [1e−6,1e6] before computing `log_prob` as minus log derivative.
This does not justify treating repeated knots as a fully audited continuous PDF.
With every knot equal, the default tail minimum still adds nonzero tails. r0 must
choose and test whether to represent atoms, regularize duplicates, or expose
quantiles without claiming a continuous distribution.
Sources: [CDF interpolation](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L929),
[derivative clamps/log density](https://github.com/soda-inria/tabicl/blob/f719c886a586ed4a29236345e319ac1ea596c478/src/tabicl/model/quantile_dist.py#L964).

The estimator averages member quantiles at matching levels and member medians.
Those are not generally the quantiles/median of an equally weighted distribution
mixture. **Derived example:** Two point-mass members at 0 and 10 have average
quantile 5 at every level; their mixture has 25th percentile 0 and variance 25.
Averaging their member variances yields 0. Both ensemble means equal 5, so checking
only the mean would miss the difference. A valid chosen aggregation rule needs
an explicit name and definition, not an implied mixture interpretation.

## Required r0 adaptations and choices before implementation

These are proposed records, not adopted code.

| Record | Why r0 cannot inherit behavior silently |
| --- | --- |
| Declared vocabulary | Build a reversible map from the declared schema; keep absent classes, singleton classes and one-class contexts. Mask only undeclared/padded output slots. Validate supported class count independently of observed labels. |
| Early target path | Preserve context-only early label injection for a TabICLv2-like candidate. If radix is retained, compute its codebook from declared classes and document unused codes; its role is representation ensembling, not final posterior decoding. |
| Late class output | A capped fixed head with all declared slots is the simplest absent-class adaptation, but remains a choice. If hierarchy is chosen, define empty-support branches and their probabilities. Do not fabricate context rows. |
| Head/task sharing | Upstream task mode chooses classification versus regression encoders/output shape. A single tiny backbone serving all three r0 task kinds with typed heads is a named r0 adaptation, not identical pretrained-checkpoint behavior. |
| Regression semantics | Choose point estimate, finite quantile output, or reconstructed distribution. Name arithmetic-knot mean versus integrated mean explicitly. Smaller quantile counts change grid coverage and tail estimation. |
| Numerical policy | Mask before arithmetic; define finite-extreme handling before float32 conversion. A finite r0 target may overflow an upstream-style float32 cast. Decide constant/near-constant scale handling and retain rejected extreme cases. |
| Distribution policy | If exposing density/CDF/intervals, define crossing correction, duplicates/atoms, tail family/support, endpoint validation and moment existence. Source tolerance clamps are implementation policies, not universal mathematical truths. |
| Original units | Verify each output quantity dimensionally, including variance and density. Distinguish quantile-sample spread from predictive distribution variance and between-member variation. |
| Ensemble policy | Specify logit/probability averaging for classification and quantile averaging/mixture construction for regression. No exact class-renaming invariance or calibration claim follows automatically. |
| Inspectable fixtures | Save declared and observed class maps, radix digits, group/leaf maps, valid-logit mask, raw/corrected quantiles, levels, target μ/s, tail parameters and decoded units. Include absent classes, crossings, duplicates, constants, asymmetric tails and unequal ensemble members. |

Public output semantics require explicit adaptation. Implementation, numerical
validation and learned-context claims remain **NOT_RUN/PENDING**.
