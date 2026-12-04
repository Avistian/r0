# Law contracts

A law contract is a small, authored JSON file that states what a sampled law should
produce: its mean, variance, range and (when known) quantiles, each with a source. A
fixed-seed large-sample test then draws from the real sampler and checks it against the
contract. Replay tests compare the sampler with a second copy of the same formula, so
they miss a wrong reading of the law; a contract does not repeat the sampler.

## Beta network scalar laws

`laws/network-beta-*.json` cover `network-beta-prior-v1` (`NetworkBetaPrior`, see
`docs/issue-28-beta-scalars.md`). `tests/priors/test_network_beta_scalar_contracts.py`
draws `n` values per contract with `r0.modules.priors.sample_network_scalar` on
`np.random.Generator(np.random.PCG64(seed))` and checks:

- mean and variance within five sampling standard errors (the variance SE uses the
  contract's fourth central moment `mu4`);
- every draw inside `range`;
- each stated quantile within five normal standard errors of the sample quantile;
- the one-sample Kolmogorov–Smirnov statistic below `1.94947 / sqrt(n)` (level 0.001);
- for `rounded` laws, `value == round(unrounded) + offset` with Python ties-to-even, on the
  integer support.

`observe: "unrounded"` means `NetworkScalarValue.unrounded`: the affine Beta draw before
rounding and before `offset`. The rounded discrete law has no stated moments.

Sources are `closed form: ...`, the parameter choices in `docs/issue-28-beta-scalars.md`, or
the numerical inverse of the regularized incomplete beta in `tests/priors/beta_law_contracts.py`,
which the contract test checks against the closed-form CDFs of Beta(1,1), (1,2), (2,1) and
(2,2). Do not cite a paper number the paper does not state, and do not cite draft ADRs.

The same checker writes the committed run summary in `docs/verification/`.

## Adding a contract

1. Add `laws/<law>-<case>.json` with the same fields as an existing file; `id` is the file
   stem. Keep `n`, `seed` and `engine` unless the contract says why it differs.
2. Fill every number from a closed form or an in-repo checked helper, and say which.
3. Add the id to the expected set in the contract test and run it.

Keep each file far below the 5000-token text cap (`scripts/check_file_tokens.py`).

Authored Gamma network weight and innovation scale laws get their own contracts in a
follow-up once they land on `main`.
