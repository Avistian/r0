# Stochastic count observations

[O’Prior §2.2](https://arxiv.org/html/2605.18971v1#S2.SS2) names Poisson and
negative-binomial marginal morphing (`OP.observation.15` and `.16`). Its text
does not specify the rate link or these parameter defaults. The following
conditional sampling laws are explicit r0 reconstructions, not exact upstream
recipe reproduction.

`MeasurementStage("poisson-count", columns, parameters)` replaces selected
continuous values with independent Poisson draws of mean
`exp(slope * x + shift)`. `negative-binomial-count` uses the same mean and a
positive `dispersion` r, drawing failures before r successes with probability
`1 / (1 + mean / r)`. Its conditional variance is `mean + mean**2 / r`.
Defaults are slope 1, shift 0 and dispersion 1. Positive, negative and zero
slopes are allowed; zero slope removes dependence on the original latent value.
These operations replace the column values rather than adding noise to them.

Stages use the measurement stream and retain initial/final RNG snapshots and
input/parameter binding. They fit no statistics on support or query rows. Existing
support-fitted quantile maps may precede them; an authored stage after them may
change the count values again. For typed count output, finish with an explicit
`ColumnEncoding(column, "count")` at unit scale, then apply missingness. Unit
encoding preserves integer samples; arbitrary scaling or later maps have their
own declared semantics.

The exponential rate must be finite and in `(0, 1000000]`; numerical underflow,
overflow and out-of-envelope values reject without clipping or retries.
Negative-binomial success probabilities rounded to zero or one also reject.
Samples above `2**53` reject to preserve exact integer representation in float64.
Existing row/column/workspace limits apply. A failure rolls back the entire
measurement stream, including draws consumed by earlier stages.

Run the example, which combines both families with typed columns and MCAR masking:

```sh
r0 generate --config configs/generation/count-observations-cpu.json --out count-run
r0 generate --config configs/generation/count-observations-cpu.json --out count-run
```

The second invocation resumes the same requested IDs. Saved tasks retain raw
source values, measurement receipts, count schema and masks. Archive validation
replays the draws; `restore_observation_source` recovers the original continuous
source for separate structural inspection. Counts of zero and constant sampled
columns are valid and are not resampled. Focused checks cover independent NumPy
oracles across three engines, late-failure rollback, typed archive restoration,
corruption rejection and guarded resume. Full source acceptance, sampled rate
hyperpriors, campaign coverage and downstream quality remain separate work.
