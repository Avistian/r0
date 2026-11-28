# Exponential-moment certificates for functional graphs

The candidate campaign's task 203 originally rejected a Gaussian-root MLP with
identity, ELU and exponential activations. The certificate retained all polynomial
moments but discarded stronger information about the Gaussian input tails. That
was insufficient to certify the final calibrated exponential's second moment.

Functional channel analysis now separately tracks the sufficient condition
`E[exp(t * abs(X))] < infinity` for every finite positive `t`. Gaussian and bounded
roots satisfy it. Finite affine combinations preserve it by Holder's inequality,
without any independence assumption. Multiplication by a bounded variable also
preserves it. The explicitly supported activations have at most linear absolute
growth: identity, standardization, ReLU, leaky ReLU, ELU, SELU, SiLU, softplus,
smooth ReLU, absolute value and square root of absolute value. Frozen finite
calibration constants preserve this bound too.

An exponential of such an input has every positive polynomial moment. It does
**not** inherit the exponential-moment certificate. In particular, a second
exponential, an exponential of a generic unbounded product or square, and an
exponential of an input known only to have polynomial moments remain uncertified.
This is a sufficient proof system, not an exact integrability solver. Existing
normalization checks remain in place. Exogenous noise paths without an explicit
tail proof continue to lose the stronger certificate conservatively.

The change affects mathematical admission only: it does not change sampled
activations, seeds, equations, calibration rows, emitted outputs or raw RNG
consumption. Certificates are recomputed rather than added to saved recipe fields.
The two new regression checks first failed against the old implementation and
then passed. The original task 203 now generates without the certification error.
Ignored evidence is retained under `docs/evidence/issue-30-campaign-admission/`.

This resolves that particular certificate gap, not the campaign's remaining
resource failures or broad portfolio qualification. Finite moments also do not
guarantee that every finite-precision evaluation avoids overflow.
