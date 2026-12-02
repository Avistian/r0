# Nonzero network innovations and linear causal readouts

This bounded correctness packet uses public APIs present at `4a5083c` (`main` at
the audit). It changes no runtime code. The current network-noise compiler was
also compared byte-for-byte with that baseline. Existing tests already cover
single-block fixed innovations and a pinned first-layer exemption; this packet
adds retained multi-stage equations, sampled statistics consumed by the runtime,
and a closed-form linear SCM with state/readout and population comparisons.

Run the [independent witness](../scripts/inspect_innovation_semantics.py) in a
fresh directory with the existing environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 scripts/run_check.py python scripts/inspect_innovation_semantics.py \
  /tmp/r0-nonzero-noise
```

The script saves three noisy-network archives, a linear-SCM archive, a matched
pair archive and a numerical receipt. The committed
[receipt](research/issue-28-nonzero-noise-receipt.json) retains exact inputs,
innovations, expected values, sampled statistics, refusal messages and moment
checks. The [source contract](issue-28-network-innovations.md) links the paper and
pinned code; their placement variants remain distinct. No full-source prior or
historical training configuration is inferred.

## Nonlinear placement and frozen statistics

For the paper placement, the literal two-stage oracle is
`h = tanh(2*x + 0.3 + 0.1 + 0.4*z0)` and
`y = tanh(3*h - 0.2 - 0.2 + 0.3*z1)`.
For both pinned-code profiles it is
`y = 3*tanh(2*x + 0.3) - 0.2 + 0.4*z1`: the first affine has no innovation.

Independent NumPy arithmetic matches fixed responses within 4.45e-16 and the
selected generated rows/zero-added-noise targets within 1.12e-16. Deliberately
moving the paper noise outside activations gives a 0.2440637760 maximum error;
moving pinned noise inside the preceding activation gives 0.4165648718. The
oracle is therefore sensitive to placement, not merely replaying the same recipe.
Generated-row checks use the public original-row innovation extractor: they prove
application of retained row draws, not an independent reconstruction of keyed RNG
addresses or the entire Gaussian distribution.

A separate independent NumPy stream checks authored uniform mean/scale laws with
shared, per-block and per-channel scopes on a 1 → 2 → 1 network. It verifies
expected stage values, exact final RNG state, 2/4/6 scalar records, replay, and
literal affine/noise outputs using those independently derived statistics.
The pinned half-normal channel-scale case verifies `0.4*abs(N(0,1))` and the
first-affine exemption. These are explicit, bounded law choices; the full paper
mean/importance distributions are not disclosed. This packet does not replace
the separate TNLU hyperprior oracle in the [P1 audit](issue-28-p1-network-option-audit.md).

## Closed-form causal graph

For independent standard Gaussians X, Zh and Zy, the declared graph is
`H = 2*X + 0.4*Zh`, `Y = 0.2*X - 1.5*H + 0.7*Zy`. Only X is observed in the
primary task; a second readout of the identical keyed mechanism exposes H for
checking. Consequently `E[Y|X] = -2.8*X` and `Var(Y|X) = 0.85`.
The wrong model that omits hidden-node noise predicts variance 0.49.

| Check on 8,192 rows | Observed value |
| --- | --- |
| Hidden innovation variance, expected 0.16 | 0.1606838857 |
| Target innovation variance, expected 0.49 | 0.4905618991 |
| Innovation covariance, expected zero | -0.0005133442 |
| Conditional residual mean, expected zero | -0.0158746770 |
| Conditional residual variance, expected 0.85 | 0.8536406746 |
| Matched hard-cut algebra maximum error | 1.7763568394e-15 |
| Fresh-population cut residual variance, expected 0.49 | 0.4984780675 |

Moment checks use fixed declared six-standard-error screening tolerances; they
are finite-sample sanity checks, not proof of Gaussianity or universal bounds.
The 0.49 wrong conditional-variance alternative falls outside the declared band.
The matched intervention `do(H=0.75)` is checked row by row:
`Y_after - Y_before = -1.5*(0.75-H_before)`, with identical X and unaffected
exogenous streams. Editing only H's readout changes the observed H values while
leaving Y exactly unchanged. Fresh-population intervention redraws exogenous
values and checks the new conditional mean/variance separately. Archive loading
and matched-pair replay retain the checked values.

## Scoped semantic dispositions and unsupported cases

The [machine-readable claims](research/issue-28-noise-semantic-claims.json) contain
five `VERIFIED_WITHIN_SCOPE` claims with explicit remaining obligations. They
upgrade specific evidence beyond a navigation-only `REVIEW_REQUIRED` pointer;
none marks the complete inventory row or paper closed. These are independent
numerical oracles executed by the author, not an independent reviewer verdict.

| Inventory ID | Verified here | Still unverified by this packet |
| --- | --- | --- |
| P1.net.05 | Frozen shared mean/scale values, RNG custody and runtime consumption. | Full source-law assembly, distributions not disclosed by the source, broad parameter ranges. |
| P1.net.06 | Distinct per-block/per-channel values, RNG custody and runtime consumption. | Every scope combination, non-Gaussian/signal-dependent extensions and full BNN composition. |
| PFN.function.08 | Nonzero per-unit Gaussian innovation capability, fixed and half-normal scale behavior. | Original PFN selected hyperpriors, full noise/activation/root/readout assembly and source RNG trajectories. |
| TA.intervention.05 | Constant state cut versus readout-only edit in a linear SCM; unchanged downstream innovation and replay. | Selection/count policies, nonlinear/native/converted targets and full environment assembly. |
| TA.intervention.08 | Fresh-population Gaussian comparison and its changed conditional moments. | Other exogenous laws, complete TAFFY policy/distribution and downstream shift effects. |

Executed refusals include nonfinite fixed innovations, an omitted undisclosed
paper mean law, a pinned profile with unsupported per-channel base-scale scope,
and gated blocks under a source placement profile. Source profiles support
sequential single-expert unskipped networks; generic `r0-explicit` extensions
have a different compatibility contract. This packet does not verify all seven
network families, vector/mixed-type causal graphs, calibrated/fitted/GP lifecycles,
P2 per-edge innovations, or I2 post-readout noise. Zero-innovation response is not
asserted to be a nonlinear conditional expectation. No learning difficulty,
training, GPU/hosted run or production throughput is measured.
