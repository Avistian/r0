# Support-only moment preprocessing

[O’Prior §2.2](https://arxiv.org/html/2605.18971v1#S2.SS2) describes support-only
location/scale and clipping before observation transformations (`OP.observation.01`
and `.02`). `SupportMomentSpec` provides this operation with explicit r0 numeric
conventions: population standard deviation (`ddof=0`), positive scale floor
(default `1e-8`), optional positive clipping multiplier, and optional standardization.
These defaults are not inferred source hyperpriors.

For each declared continuous column, fitting uses exactly `context_indices`.
It computes mean m and standard deviation s, then effective scale
`max(s, scale_floor)`. If `clip_sigma=k` is supplied, all rows are clipped to
`[m-k*effective_scale, m+k*effective_scale]`. If `standardize=True`, the clipped
or unchanged values become `(x-m)/effective_scale`. At least one operation must
be enabled. A constant support column retains zero standard deviation; its floor
is reported, not hidden. Query values never update any fitting statistic.

Use `ObservationRequest(..., moments=(SupportMomentSpec(0, clip_sigma=3),))`.
The stage order is moments, support-fitted quantiles, numerical measurements,
typed encodings, and missingness. Target transforms/noise retain their own order
and custody. Clipping is an explicit declared operation; nonfinite intermediate
bounds or outputs otherwise fail. Fits retain calibration row indices, support
value digests, mean, unfloored standard deviation, effective scale and bounds.
`apply_support_moments` also exposes the numerical map and receipt directly.

```sh
r0 generate --config configs/generation/support-moments-cpu.json --out moments-run
r0 generate --config configs/generation/support-moments-cpu.json --out moments-run
```

This example preprocesses two columns before Poisson/negative-binomial counts,
count encoding and MCAR masking. New tasks use `r0-missing-observation-v7`;
archive validation recomputes support fits from retained source values before
replaying later stages. Changed fits or request controls reject. Source restore
recovers the original input/target arrays. Empty moments do not change older
receipt versions or campaign/run configuration identities.

The helper admits finite CPU float64 matrices, unique valid support indices,
unique continuous columns, and explicit resource caps before making fitting
copies. Scaling the mean/variance calculation avoids squaring large raw values;
nonfinite output remains a reported failure. These operations supply a required
preprocessing component, not full observation-profile/hyperprior or 100M acceptance.
