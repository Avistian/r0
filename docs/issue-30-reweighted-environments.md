# Finite-pool environment reweighting

`ReweightedEnvironmentRecipe` and `EnvironmentWeightPlan` implement
`TA.boundary.01`–`.04` through public generation, archive decoding, inspection,
and online delivery. The source is an explicitly frozen continuous
`FunctionalCausalRecipe`; this does not claim the whole TAFFY causal prior.
Multi-environment assembly is a separate capability (`TA.boundary.05`).

[TAFFY Appendix A.2/Table 3](https://arxiv.org/html/2610.07559v1#A1.SS2) specifies
exponential label scores, negative standardized covariate distance, and
class-normalized conditional distance weights. Their strength is calibrated by
empirical KL divergence of 0.1 nats on the candidate pool. Conditional weights
preserve the pool's class masses. Rows are sampled with replacement; exact
class proportions need not survive finite sampling. Regression uses ten label bins.

## Explicit implementation choices

- Freeze pool size, score seed, KL target/tolerance, tau and bisection limits.
  The named r0 regression convention uses equal-width candidate-pool bins;
  the paper does not disclose its binning convention. Constant feature scales
  become one. Absent strata have zero mass, not invented rows.
- Label scores are uniform on [0,1] for represented strata. Covariate centers
  are uniform within standardized pool bounds. Conditional centers use those
  same global bounds, separately for each represented class.
- Calibrate a single nonnegative tau; conditional weights normalize inside each
  class before multiplying by its original pool mass. Bisection retains tau,
  achieved KL, attainable limit and iteration count. Nonfinite values,
  unattainable targets, and exhausted caps refuse. Unlike source redraw prose,
  this bounded operator never silently retries an environment.
- Retain all pool scores, weights, strata, centers, normalization, selected row
  indices and pool identity in privileged mechanism metadata. Reopening and
  inspection reproduce the exact selection. These records are for diagnostics,
  not predictor inputs.
- Source scores remain underlying generating scores. Output probabilities are
  `None`: the original conditional posterior is generally wrong after label or
  conditional reweighting. This wrapper does not report it as the new oracle.
- Pool selection is independent of the episode partition. The declared split
  changes a separately keyed permutation, preserving selected inputs/targets
  and source identity. Context/query duplicates can occur through replacement
  sampling and are counted explicitly; this is not fresh independent-row evidence.

The pool has 16–4,096 rows, up to 64 features, and explicit source memory/parameter
admission. Generation supports CPU explicitly. These local limits are not a
large-scale throughput or RSS guarantee. No weak/constant task is rerolled to
make it look more useful; zero-KL is available as an explicit uniform control.

## Run and inspect

```sh
r0 generate --config configs/generation/label-environment-cpu.json --out label-env
r0 generate --config configs/generation/covariate-environment-cpu.json --out covariate-env
r0 generate --config configs/generation/conditional-environment-cpu.json --out conditional-env
python scripts/run_check.py python scripts/reweighted_environment_walkthrough.py --out /tmp/weight-proof
```

The retained [receipt](examples/reweighted-environments/report.json) records nine
actual tasks: every operator across regression, binary and multiclass targets.
An independent scalar probability/KL calculation and SciPy root finder check the
calibration. Saved/online identity, inspection and zero-new-task resume pass;
no task was acknowledged as trained. The receipt binds executed numerical sources.

Public tests additionally check within-class mass preservation, source replay,
regression binning, bounded/constant-pool refusals and tampered-weight rejection.
Independent review found a split identity defect; a retained RED/GREEN regression
now checks both unchanged population identity and changed context assignment.
