# GP length scale explains a finite-corpus readiness gap

The controlled diagnostic completed **192/192 reports**, with all constant,
Ridge and LightGBM R² values defined. It holds eight seeds, inputs, context/query
splits and learner budgets fixed across length scales 1/2/4/8 and observation
noise ratios 0/0.5, at 2/8/32 active dimensions. All 256-row tasks have 192 context
rows; fitting uses 128 and scoring uses the other 64. Query labels are unused.
Common feature prefixes match across dimensions, and changing observation noise
preserves exact noiseless scores. Archives regenerate exact inputs and targets.

The 32-dimensional, length-scale-one regime has almost independent latent GP
values on Gaussian rows. Its poor probe scores are consistent with that geometry,
not evidence of an implementation bug. Dimension here means **active kernel
coordinates**; nuisance columns do not automatically increase kernel dimension.

## Independent geometry

The actual configuration is independent `N(0,I)` inputs, no truncation, and a
single unit-diagonal isotropic RBF kernel:

`k(x,x') = exp(−||x−x'||² / (2ℓ²))`.

Since `x−x' ~ N(0,2I)`, integrating the Gaussian quadratic gives
`E[k(x,x')] = (1 + 2/ℓ²)^(−d/2)` for distinct independent rows. The driver checks
these configuration assumptions before applying the formula. Its independent
NumPy distance calculation matches the implementation's kernel matrix to maximum
absolute error **6.67×10⁻¹⁶**. Raw expected/native matrices and context inputs are
retained in compressed packets. This checks kernel arithmetic, not every GP
sampler/source contract.

| Active dimensions 32 | ℓ=1 | ℓ=2 | ℓ=4 | ℓ=8 |
| --- | ---: | ---: | ---: | ---: |
| Theoretical mean cross-row kernel | 2.32e−8 | 0.00152 | 0.15190 | 0.61119 |
| Empirical mean, median over seeds | ≈2e−8 | 0.0016 | 0.1530 | 0.6115 |
| Centered participation ratio | 191 | 191 | 109 | 42 |
| Constant R², no observation noise | −0.009 | −0.010 | −0.017 | −0.011 |
| Ridge R², no observation noise | −0.277 | −0.274 | 0.059 | 0.665 |
| LightGBM R², no observation noise | −0.151 | −0.093 | 0.126 | 0.376 |
| Ridge R², noise ratio 0.5 | −0.247 | −0.235 | 0.096 | 0.521 |
| LightGBM R², noise ratio 0.5 | −0.110 | −0.112 | 0.091 | 0.293 |

Scores are eight-seed medians, not acceptance thresholds. At 32 dimensions and
ℓ=4 without observation noise, LightGBM ranges from −0.089 to 0.225; this is a
weakly learnable contrast, not reliable success on every seed. At ℓ=8, Ridge ranges
0.587–0.803. The small paired cohort does not establish a universal noise ordering.

Participation ratio is `tr(K)² / sum(K²)`. The centered value uses `HKH`, separating
shared constant covariance from variation across rows. The formula describes the
latent kernel before output calibration and observation noise; it is not a claim
about the correlation of final normalized/noisy labels.

## Usable profiles under this tested budget

| Configuration | Supported use in this finite diagnostic |
| --- | --- |
| 2 active dimensions, ℓ=1 or 2 | Nonlinear learnable controls: noiseless median LightGBM R² 0.690/0.828 versus Ridge 0.154/0.509. |
| 2 active dimensions, ℓ=8 | A largely linear control at these rows: Ridge median R² 0.954. |
| 32 active dimensions, ℓ=8 | Stronger learnability contrast; Ridge median R² 0.665 without added noise and 0.521 with ratio 0.5. More linearly predictable than the shorter-scale cases. |
| 32 active dimensions, ℓ=4 | A challenging structured contrast; retain its weak and negative seed outcomes. |
| 32 active dimensions, ℓ=1 or 2 | Explicit near-independent stress controls; do not treat a valid GP family label as proof of learnability. |

These are conditional choices for the stated Gaussian-input, context and baseline
protocol. No generator default, mixture weight, task filter or source profile was
changed. They are not claimed to reproduce a paper checkpoint.

## Retained evidence and reproduction

[Summary](examples/gp-lengthscale-readiness/summary.json) and
[all 24 strata](examples/gp-lengthscale-readiness/strata.csv) retain settings,
source/driver fingerprints, backend versions and seed ranges. Full per-case rows
are split by dimension/noise:
[2D/0](examples/gp-lengthscale-readiness/d2-noise0.0.csv),
[2D/0.5](examples/gp-lengthscale-readiness/d2-noise0.5.csv),
[8D/0](examples/gp-lengthscale-readiness/d8-noise0.0.csv),
[8D/0.5](examples/gp-lengthscale-readiness/d8-noise0.5.csv),
[32D/0](examples/gp-lengthscale-readiness/d32-noise0.0.csv),
[32D/0.5](examples/gp-lengthscale-readiness/d32-noise0.5.csv).

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/diagnose_gp_lengthscale/run.py \
  --out /tmp/gp-lengthscale-new
```

The fresh destination retains every requested case, failures, context-fold
predictions, kernel matrices, archive replay and packet hashes. The constant
predictor uses only the fit-context mean; other models reuse the existing offline
readiness harness. Geometry uses context features and never enters a learner.
The internal kernel entry point is used only for the independent arithmetic audit.

The already-planned eight-case 32D/noiseless subset also used the public
`probe_learning_curve` API from [#168](https://github.com/Avistian/r0/pull/168), in an
isolated integration checkout. Its [provenance](examples/gp-lengthscale-readiness/curve-provenance.json),
[summary](examples/gp-lengthscale-readiness/curves-summary.json) and
[48 fold records](examples/gp-lengthscale-readiness/curve-folds.csv) remain separate
from the fixed offline protocol. All eight reports are available. At ℓ=1, increasing
fit size 32→128 improves Ridge median derived R² −2.146→−0.545 without beating the
constant; at ℓ=8 it improves 0.201→0.629. Random-forest R² improves 0.091→0.319 at ℓ=8.
These are two seeds with three repeated holdouts, not 48 independent tasks. R² is
derived from retained original-unit predictions; the public bounded loss is also
retained. With that API installed, `curves.py --study <packet> --out <fresh-path>`
recreates the explicit subset without regenerating tasks.

Two focused tests check known Gaussian/rank controls, reject an incorrect native
kernel and refuse an incompatible input-law assumption. No downstream training
benefit or throughput measurement follows from these diagnostic results.
