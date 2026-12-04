# PFN GP hyperprior: raw covariance and retained numerical limits

`PFNGPHyperpriorRecipe(task, inputs)` binds `PFN.function.02` through the public
`generate_task`, recipe decoder, saved generation, online stream and inspection.
It is regression-only, with all declared input features active and caller-explicit
input distribution. Existing normalized `GaussianProcessRecipe` behavior is unchanged.

[PFN Appendix E](https://arxiv.org/html/2112.10510v1) specifies a zero-mean
Matérn 5/2 covariance with Gamma shape/rate priors: diagonal noise `(0.0001, 1)`,
output scale `(2, 0.15)`, length scale `(3, 6)`. These are covariance variances,
not standard deviations: `K = output_variance * Matern52(distance / length)` and
`Cov(y | X, hyperparameters) = K + noise_variance * I`. Observation noise uses
`exp(log_noise_variance / 2)`. There is no calibration standardization that could
erase output scale. The existing kernel combiner normalizes mixture weights;
this path therefore computes the unit Matérn covariance and multiplies it by the
sampled output variance explicitly.

For shape `a=0.0001`, direct binary64 Gamma sampling often returns zero. Rejecting
those draws would condition the prior on unusually large noise. Instead the
implementation uses the exact Gamma augmentation identity
`G(a) = G(a+1) * U**(1/a)` and retains `G(a+1)`, `U`, and the log variance.
The standard deviation is exponentiated directly from half the log variance,
even when the variance itself underflows. If the standard deviation also
underflows, a **recorded binary64 zero-noise limit** is used. This is a numerical
adaptation, not an exact positive real draw or a source cutoff. There are no
rerolls, clipping, minimum noise floors or survivor selection. An exactly zero
uniform or nonfinite/nonpositive augmentation/output/length draw refuses with
all four attempted scalar draws attached to the exception.

Rows are bounded at 1024, with explicit causal parameter/working-memory limits.
These are operational admission bounds, not truncations of the hyperprior.
The latent covariance uses a symmetric eigen square root. Negative eigenvalues
within the documented dimension-dependent binary64 roundoff tolerance are set
to zero; larger indefiniteness/nonfinite factorization refuses without retry.
The complete finite joint row draw remains the sampling unit, not an evaluable
independent-row function. Changing the context split preserves source population.

## Retained independent witness

[Manifest and summary](research/pfn-gp-hyperprior/summary.json) cover all 12
predeclared IDs, each with 16 rows and two caller-declared uniform features.
All 12 completed; zero failures/pending. Saved and online records match, public
decoded replay matches, and resume attempts zero tasks. Individual `task-*.json`
files retain inputs, latent scores, observations, Gamma draws, noise innovations
and covariance. A separate nested scalar calculation of Matérn entries differs
by at most `3.552713678800501e-15`.

Eight tasks have binary64 noise variance underflow, seven have standard deviation
underflow. The eighth demonstrates that taking the square root of an already
underflowed variance would incorrectly erase representable noise. Every task is
retained. Reconstruct with `scripts/verify_pfn_gp_hyperprior.py --out NEW_DIRECTORY`.
Initial focused validation caught the normalized-mixture-weight mismatch; the
literal covariance oracle failed all 256 entries before the explicit variance
multiplication, and passes afterward. This is finite implementation evidence,
not PFN posterior/model-training reproduction. Training is `NOT_RUN`; exact
source input-distribution equivalence is not asserted.

## Disclosed fixed RBF profile

`PFNGPHyperpriorRecipe(task, inputs, prior="fixed-rbf")` binds `PFN.function.01`
through the same unnormalized engine: RBF length .6, output variance1 and
observation variance1e-4 (standard deviation .01). No Gamma draws are consumed.
The [fixed profile witness](research/pfn-gp-fixed/summary.json) retains twelve
predeclared tasks, scalar RBF covariance reconstruction, saved/online/decoded
parity and zero-attempt resume. Both profiles retain scalar noise reconstruction
from latent score plus recorded standard-normal innovation. The earlier Gamma
witness predates the explicit prior discriminator; the refreshed manifest adds
it without changing the existing Gamma random stream.

Inspection validates the population task envelope as well as deterministic tensors.
A retained RED/GREEN regression covers forged task-type metadata; archive-loaded
tasks pass the same validator. This does not claim posterior correctness.
