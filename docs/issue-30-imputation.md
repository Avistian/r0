# Observed-support imputation and original missingness custody

[O’Prior §2.2](https://arxiv.org/html/2605.18971v1#S2.SS2) names support-derived
mean, median, constant, sampled-support and Gaussian-around-mean imputation
(`OP.observation.25`–`.29`). `ImputationSpec` makes these choices explicit per
column, with retained fitting rows and draw receipts. Sampling details and
numeric conventions below are named r0 choices, not exact upstream hyperpriors.

| Strategy | Fill for each missing cell |
| --- | --- |
| `mean` | Mean of unmasked support values |
| `median` | Median of unmasked support values; midpoint for even size |
| `constant` | Declared finite `value` (default zero) |
| `sampled-support` | Independent uniform selection with replacement from unmasked support values |
| `gaussian` | Support mean plus `gaussian_scale * population_std * N(0,1)`; scale defaults to one |

Support values are the measured/encoded observations immediately before masking,
not the raw latent source. Fitting excludes every masked support cell. Query
values and masked values never become fallback donors. With no observed support,
nonconstant strategies fail explicitly; a declared constant is still valid.
Constant support is valid: Gaussian noise then has zero spread but still retains
its requested draws. Means/variances use scaled arithmetic; nonfinite fills fail.

Mean, median and Gaussian fills require continuous columns. Constant and sampled
support also work for count, binary, ordinal and categorical columns, subject to
their existing integer/vocabulary contracts. No rounding or category repair is
implicit. Selected columns are unique; unselected missing cells remain missing.
The ordered specifications and all controls are part of the saved identity.

Use `ObservationRequest(..., imputations=(ImputationSpec(0, "mean"),))`.
Imputation follows moments, quantile maps, measurements, encodings and the declared
mask. The separate keyed imputation RNG leaves the masking stream unchanged.
Invalid late draws or typed fills roll back its entire transaction. The public
`impute_observation` helper exposes the same numerical operation with caller-owned
RNG, finite pre-mask values, original mask and explicit support row indices.

```sh
r0 generate --config configs/generation/imputation-cpu.json --out imputed-run
r0 generate --config configs/generation/imputation-cpu.json --out imputed-run
```

This example uses all five strategies on different columns, after declared
preprocessing/noise and MCAR masking. Saved tasks use `r0-missing-observation-v8`.
Their prediction inputs contain the fills; `missing_mask` marks only remaining
NaNs, so episode conversion does not discard imputed values. Original masking
remains reconstructible from the retained mask plan, draw snapshots and source
values. The imputation receipt binds the full pre-mask values/mask/support indices,
records original/remaining missing-cell counts, observed fitting rows, filled row
indices, realized fills and random draws. This is privileged provenance, not an
automatically appended predictive indicator column.

Archive validation replays original masking and support fitting, then checks
filled arrays, remaining masks and complete receipts. Source restoration returns
the original generator inputs. Resume matches the requested fill strategy and
parameters; changed controls cannot silently reuse the same run. Empty imputation
requests retain older receipt versions and canonical campaign/run identities.

No task is repaired by changing strategies when its observed support is empty.
The failure stays in normal run accounting. Sampled strategy hyperpriors, predictive
missingness indicators, adaptive policies and production coverage remain open.
