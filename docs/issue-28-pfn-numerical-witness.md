# Original PFN initializer: independent numerical witness

This packet checks the opt-in initializer and activation composition at generator
source `1fb9c29` (#162); the [initializer contract](issue-28-pfn-original-initializer.md)
links the pinned upstream source and its adaptation boundaries. It addresses a narrower gap than the paper-delivery audit:
archive equality proves identity, but does not independently prove the sampled
function or emitted labels obey the declared equations.

The [reproduction script](../scripts/inspect_pfn_initializer.py) uses a separate
NumPy generator to reconstruct all Gaussian parameters and Bernoulli masks from
literal seeds. Its oracle never calls the r0 evaluator, reads r0 sampled parameter
records, or uses generated labels to construct the expected result. The public
sampler/evaluator and saved task are compared against this independent arithmetic.

The declared composition has widths 3 → 8 → 5 → 1, weight scale 0.4, first matrix
unmasked, all biases masked, and Gaussian standard deviation divided by keep
probability for masked parameters. Each hidden affine output gets tanh or ReLU;
the final affine is identity-activated. This is equivalent to the pinned source's
first linear layer followed by activation/linear stages when innovations are zero.
It uses `placement="after"`, `output_activation=False`; placing activation before
the first linear layer would be a different function. The earlier initializer
CLI config is an authored capability example, not this source-order witness.

The [receipt](research/issue-28-pfn-numerical-receipt.json) covers three NumPy
engines (PCG64, Philox, MT19937), two activations and dropout probabilities 0.2/0.7:
12 independently checked cases, with literal four-row inputs and expected outputs.
It includes environment, seeds, geometry, archive hashes and per-case errors.

| Check | Observed result |
| --- | --- |
| Complete independent raw RNG state | Exact equality for all cases. |
| Literal-input forward values | Maximum absolute error 2.7755575615628914e-17. |
| Generated 16-row task scores and zero-noise regression targets | Independent forward on generated inputs agreed within 1e-12 relative/absolute tolerance; maximum score error 4.440892098500626e-16. |
| Wrong unmasked-bias alternative | Maximum discrepancy per case ranged from 0.0020423510015883384 to 2.2841448263217927; the witness distinguishes this wrong law. |
| Archive load and recipe decode | Targets/recipe identity retained; decoded function matched independent expected values. |
| Valid degenerate realization | One case had constant scores and was retained without resampling. This is not a useful-difficulty claim. |
| Nonfinite input | Public evaluation refused it. |
| Overflowing parameter initialization | Explicit failure; both named/raw RNG streams restored exactly. |
| Singular dropout probability one | Rejected before sampling. |

Reproduce in a fresh directory using the existing verification environment:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python3 scripts/run_check.py python scripts/inspect_pfn_initializer.py \
  /tmp/r0-pfn-numerical-witness
```

The script saves all 12 archives and its receipt. It refuses to overwrite an
existing output directory. This is a local CPU correctness witness, not a
benchmark. Archive byte hashes are identities of retained artifacts, not promised
cross-environment ZIP reproducibility. The initial development run stopped because
the witness expected the wrong wording for an already-working finite-input guard;
the corrected witness checks the actual public refusal without changing runtime.

Remaining proof is explicit: nonzero source innovation placement/scopes,
architecture hyperprior assembly, source roots/readouts/preprocessing, other
causal/network source families and their meaningful compositions are not certified
by this packet. No complete source prior, GPU correctness, learning difficulty,
all-generator acceptance or production scale follows from these 12 cases.
