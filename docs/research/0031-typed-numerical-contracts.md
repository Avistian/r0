# Issue 31: typed inputs and output counterexamples

Status: research only; no learner implementation or numerical policy selected.
Baseline source: `7575b74525d1594ebed8d7261c0daf139cfb5617`, especially
[episodes](../../src/r0/modules/episodes/__init__.py). These findings apply to
the [modern architecture investigation](../plans/0031-modern-architecture.md).

## Valid episode values are not automatically safe tensor values

`Row` rejects non-finite floats but permits Python integers. The typed validator
accepts continuous/count/binary/timestamp numbers, categorical strings and ordinal
strings from a declared order. These contracts do not establish float32 or float64
representability, safe variance calculations or safe periodic-encoding arguments.

The following standard-library arithmetic was evaluated locally on 2026-12-04;
it is numerical research, not a model test or evidence of an existing learner bug.

| Literal case | Observed arithmetic | Consequence for a future adapter |
| --- | --- | --- |
| `1e308 - (-1e308)` | Both inputs finite; subtraction is `inf`. | Rejecting non-finite inputs does not prevent overflow during centering. |
| `sum([1e308, 1e308])` | `inf`, though the exact mean is representable as `1e308`. | Naive mean calculation can fail on a constant column. |
| `10**18`, `10**18+1` | Distinct integers; equal after conversion to Python float. Subtracting in integer arithmetic first preserves the difference `1`. | Nanosecond timestamps can lose differences before any float64 normalization occurs. |
| No observed context values | Count zero; mean undefined. | All-missing needs a declared state, not division by zero or query-fitted statistics. |

Reproduce the first three with Python's built-in arithmetic; no repository model
or third-party code is required. The exact constant-column mean was also checked
with `fractions.Fraction.from_float`.

Potential policies remain alternatives: bounded admitted raw values, stable scaled
statistics, context-fitted robust transforms, and explicit saturation with recorded
thresholds. A stable algorithm still needs overflow checks on its final output.
Rejecting values has a coverage cost; clipping changes information. Neither choice
should be hidden inside a claim to support arbitrary finite episode inputs.

These are not only hypothetical contract inputs. Existing
[tree extreme-case cards](../../tests/fixtures/tree_extremes/README.md) include
`extreme-finite-leaves` with targets at the largest finite float64, subnormal
leaves, exact cancellation and an `imbalanced-classes` task with a declared class
absent from generated rows. The cards describe generator arithmetic and saved
replay; they do not establish that a future float32 learner can represent those
tasks. A learner compatibility report must retain their disposition explicitly.

## Typed representation questions to settle

| ID | Input state | Required distinction or decision | Concrete later fixture |
| --- | --- | --- | --- |
| NUM-01 | Continuous values | Scaling, clipping/extrapolation, precision, context-only fit | Context `[-1e308, 1e308]`; ordinary query alone and with extreme query. |
| NUM-02 | Counts | Whether an explicit log transform is used; integer range and rounding | `0`, `1`, a large exact integer, and a missing value. |
| NUM-03 | Binary | Zero is observed, not missing/padding | Same row with `0`, `1`, `None`, and an excluded padded slot. |
| NUM-04 | Categories | Nominal identity, context vocabulary, deterministic ties, unknown versus retained/rare | Context `a,a,b,c`, queries `b,d,None`; permute context. |
| NUM-05 | Ordinals | Schema order versus context frequency; ordinal distance policy | Declared `low,medium,high`, context only `low`, query `high`. The declared rank remains available. |
| NUM-06 | Timestamps | Epoch unit, centering precision, scale, supported integer range | Adjacent integer nanoseconds at `10**18`; equivalent seconds encoding when exactly representable. |
| NUM-07 | Constant columns | Explicit scale fallback, including near-constant values | Context `[7,7]`, queries `7,8`; no query changes the fitted scale. |
| NUM-08 | All-missing columns | Missing-state representation and any query-observed fallback | Context `[None,None]`, queries `None,7`; the latter must not fit context statistics. |
| NUM-09 | Padded columns/rows | Structural exclusion before arithmetic, grouping and normalization | Add excluded slots containing extreme values; admitted outputs unchanged. |
| NUM-10 | Periodic inputs | Safe multiplication by frequencies, extrapolation and aliasing | Finite extreme input and frequency product that overflows; distinct values with equal periodic representation. |

Unknown ordinal labels are invalid at the existing episode boundary; an ordinal
category absent from context but present in the declared order is valid. These are
different cases. A generic categorical unknown policy must not erase that distinction.

Feature grouping must use each episode's actual feature count, not the padded batch
width. Otherwise the modulo wraparound in groups such as `(j,j+1,j+3)` changes with
unrelated batch members. For one or two real features, repeated group members are
possible and need an explicit source-faithful or adapted rule. Missing values are
real cells; padded cells are outside the table and must not become group neighbors.

## Numerical encoding alternatives

The primary [numerical-embedding paper](https://arxiv.org/html/2203.05556v2#S3)
compares learned linear mappings, piecewise-linear encodings and periodic mappings.
Its quantile-based bins are fitted on training values and remove zero-width bins;
it also considers target-aware bins. These facts identify alternatives, not a
performance prediction for r0's tiny model.

For r0, any data-dependent bin fit belongs to context. Target-aware feature bins
may use context targets, but must be identified as supervised preprocessing and
included in cache identity. Changing a query target cannot affect them. Constant
columns can collapse all empirical bin edges, so a fixed-width tensor interface
needs an explicit effective-bin mask or fallback.

Periodic features are bounded after sine/cosine, but their arguments can overflow
before those functions execute. They also do not make nominal category IDs metric.
A separate typed encoding policy is still needed for category identity, missingness
and ordinal order. This remains open even when the backbone follows a recent paper.

## Output meanings that must not be conflated

For a finite bar head with intervals `[0,1]` and `[1,4]`, equal masses `(1/2,1/2)`
mean densities `(1/2,1/6)`. The mixture mean is `1.5`; its median is `1`.
These are analytical values, also checked with exact rational arithmetic locally.
Averaging bin centers without mass weights is not a general decoder, and comparing
mass to density gives different units. The [PFN paper](https://arxiv.org/html/2112.10510v5#A5.SS2)
explicitly divides finite-bin mass by width and describes tail distributions for
unbounded support. A bar design is distinct from TabICLv2's quantile output.

A quantile grid is likewise not a categorical probability vector. Sorting quantile
values repairs order, but does not choose tails, assign uncertainty calibration or
make an unweighted finite-grid average exactly equal to a reconstructed distribution's
mean. That equality must be checked against the selected reconstruction formula.

Declared classes absent from context must remain possible outputs. With declared
`(a,b,c)`, context labels all `a`, and three zero logits, softmax gives `(1/3,1/3,1/3)`.
Masking classes based on observed context labels would instead give `(1,0,0)` and
silently change the task. This example does not recommend uniform predictions;
it distinguishes schema-valid outputs from observed labels.

Regression original-unit decoding also has a numerical contract. An affine decoder
`location + scale * prediction` can overflow despite finite factors. Replacing a
constant target scale with one is a representation convention, not a guarantee
that arbitrary initial parameters predict the constant target. A special constant
target predictor would be a separate explicit behavior.

## Next disposition

These counterexamples should constrain a future typed adapter and named output
contract once architecture research is agreed. No tests were added that presuppose
an implementation. Model behavior, CPU timings and learned performance are NOT_RUN.

## Executed normalizer counterexample: batch fallback can affect another row

The [source-isolation audit](0031-query-isolation-source-audit.md) found a
whole-query clipping fallback after a normalizer raises `ValueError`. A subsequent
standalone dependency probe established a genuine normalizer trigger, without
importing upstream code or constructing a learner. This is stronger than a
monkeypatched exception, but remains narrower than full-estimator execution.

Environment: NumPy 2.5.5, scikit-learn 1.9.1; CPU; OMP/OPENBLAS/MKL thread limits
each one. Fit StandardScaler on context `[0,1,2,10]`, then fit a standardized
Yeo–Johnson PowerTransformer on that scaled context. The following query values
are explicitly **already in scaled coordinates**. Query A is 3; query B is the
extreme negative value in the table.

| dtype | B | fitted Yeo–Johnson lambda | A transformed alone | A after clipping to fitted context range |
| --- | --- | --- | --- | --- |
| float32 | -1e38 | -0.654090404510498 | 1.752816081047058 | 1.5294594764709473 |
| float64 | -1e308 | -0.6540903426535256 | 1.752816407663055 | 1.5294595761755683 |

Transforming `[A,B]` raised `ValueError` in both dtypes: input contains infinity
or a value too large for the dtype. Both emitted `overflow encountered in expm1`.
The admitted query inputs were finite; the overflow arose during transformation.
Context upper bounds were about 1.70422494 and 1.70422489 respectively, so clipping
also changes the unrelated extrapolating A. This gives a concrete local trigger
for the source-audited fallback's batch coupling at the normalizer boundary.

Minimal research reproduction, using installed dependencies only:

```python
import numpy as np
from sklearn.preprocessing import PowerTransformer, StandardScaler

context = np.array([0, 1, 2, 10], dtype=np.float64).reshape(-1, 1)
scaled = StandardScaler().fit_transform(context)
normalizer = PowerTransformer(method="yeo-johnson", standardize=True).fit(scaled)
a = np.array([[3.0]])
print(normalizer.transform(a))
# This raises ValueError after overflow in the fitted power transform:
normalizer.transform(np.array([[3.0], [-1e308]]))
# Evaluate separately after observing the exception:
# normalizer.transform(np.clip(a, scaled.min(axis=0), scaled.max(axis=0)))
```

Not established: upstream custom-scaler parity, full-estimator admission of this
raw dataset, the effect of subsequent outlier handling, cache behavior, or any
changed final prediction. Those remain NOT_RUN. The result motivates a row-local
or predeclared context-only numerical policy; it does not authorize implementation.
