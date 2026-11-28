# Exponential heteroscedastic measurement noise

[O’Prior §2.2, equation 4](https://arxiv.org/html/2605.18971v1#S2.SS2) describes
noise amplitude growing exponentially with the magnitude of a standardized
feature. `MeasurementStage("exponential-heteroscedastic-noise", columns, parameters)`
implements `x + scale * exp(slope * abs(x)) * epsilon`, with independent standard
normal epsilon for every selected cell. Scale is nonnegative; slope is any finite
real number. Defaults are both one. Negative slopes are an explicit r0 extension
with decreasing amplitude. Exact source hyperparameter distributions and automatic
original-unit sigma coupling are not claimed.

When composed after `SupportMomentSpec`, x is the support-standardized observation
at that stage. Scale is expressed in those units. To control extreme amplification,
configure support-derived clipping explicitly; there is no silent amplitude cap.
This is distinct from existing `heteroscedastic-noise`, whose amplitude is
`scale + slope * abs(x)` and whose slope is nonnegative. Both laws remain selectable;
existing serialized stages keep their original arithmetic and identities.

The measurement stream records input/parameter binding and initial/final RNG
snapshots. Zero scale still consumes its normal array. Nonfinite output fails and
rolls back the complete measurement pipeline, including earlier stage draws.
Subsequent missingness operates on the observed noisy values under its declared
mask policy. Saved raw source values remain available for separate structural
replay and restoration.

```sh
r0 generate --config configs/generation/exponential-noise-cpu.json --out exponential-noise-run
r0 generate --config configs/generation/exponential-noise-cpu.json --out exponential-noise-run
```

The example uses support-only standardization and three-scale clipping before
exponential noise, then MCAR masking. Tests compare all three slope regimes
against scalar arithmetic across three RNG engines, check exact stream replay,
zero-scale draws, overflow rollback, saved observation validation and resume.
This completes a selectable equation-level variant, not the full sampled noise,
curriculum or production coverage requirements of #30.
