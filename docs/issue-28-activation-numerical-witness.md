# Retained numerical evidence for the 27 activation inventory entries

This packet checks the declared r0 activation components at main `4a5083c`, not
whole paper generators. Existing activation tests already cover these entries;
this adds an independently inspectable, exact-ID numerical packet with original
inputs, expected values, observed values and explicit interpretation limits.

The [script](../scripts/inspect_activation_inventory.py) compares the public
`CausalActivation.apply` interface with Python `math` equations. Its expected
values never call an r0 or PyTorch evaluator. All **27 ACT inventory IDs** are
accounted for, with 108 float32/float64 scalar-column/vector comparisons, row permutation and chunking,
and seven explicit domain/nonfinite refusals. The finite inputs include negative
values, zeros, duplicate channel values, interval endpoints, and values beyond
the ReLU6 clamp. Logarithms use positive inputs, with zero and negative domains
checked separately as refusals. Fractional power also has a positive-domain control; output dtype and shape are checked. No generator runtime was changed.

Read the [summary](research/activation-numerics/summary.json) and its seven case
files. They retain the source/script hashes, library versions, authored parameters,
input matrices, independent expected outputs, observed outputs and tolerances.
The [semantic claims](research/activation-numerics/semantic-claims.json) retain
one explicitly scoped claim per original inventory ID. These component checks
do not close each ID's source composition and calibration obligations.

## Conventions that must not be mistaken for paper reproduction

| Entry | What this packet actually verifies |
| --- | --- |
| `ACT.rank` | Stable ordinal rank **across channels within each row**, with channel position breaking ties. A one-channel row maps to zero. This is not a fitted population CDF or proof of the unpublished P2 axis/normalization convention. |
| `ACT.smooth_relu` | The declared r0 Softplus interpretation with authored beta 2. This does not establish a peer's unnamed smoothing law or sampled beta distribution. |
| `ACT.step`, `ACT.heaviside` | Strict positive threshold, including value zero at input zero. Other tie conventions are distinct options. |
| `ACT.power` | The authored exponent 3, plus refusal of a negative base with exponent 0.5. This is not exhaustive verification of every supported exponent. |
| Leaky ReLU, ELU, Softplus, modulo | Explicit slope 0.2, alpha 2, beta 2 and period 2.5. These are witness parameters, not inferred paper hyperpriors. |
| Other pointwise activations | Their named mathematical equations on the retained finite inputs. No sampling frequency, complete source assembly or downstream usefulness is implied. |

Row chunking and permutation do not change output. For rank this invariance is
over **rows**, not a claim that tied columns have permutation-invariant ordinal
ranks. Calibration, input/output transforms, stochastic GP/Fourier activations,
source selection frequencies, scalar/vector graph placement and meaningful
compositions retain their existing separate checks and unresolved qualifications.

## Reproduce

Use a fresh output directory and the existing verification environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 scripts/run_check.py python scripts/inspect_activation_inventory.py \
  /tmp/r0-activation-numerics
```

The script refuses to overwrite a directory and checks exact inventory-ID
agreement before reporting success. This is a bounded local CPU equation witness,
not a timing benchmark, all-generator sign-off, or distributional acceptance test.
