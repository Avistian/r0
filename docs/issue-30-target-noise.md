# Additional target observation noise

`TargetNoisePlan` configures a separate observation process through
`ObservationRequest.target_noise`. It does not change the sampled latent function,
its scores, original target adapter, or input draws. These are named r0 extensions,
not claimed paper/checkpoint defaults.

## Regression

`gaussian`, `laplace` and `student-t` add
`scale * (1 + heteroscedasticity * abs(source_target)) * draw` to each source target.
Draws respectively have standard normal, unit-scale Laplace and Student-t(`df`)
laws. Scale is in the source target's units, **not** a fitted signal/noise ratio.
There is no normalization on context or query rows. Student degrees of freedom
may be below two; no finite variance is claimed in that case. Overflow fails
without clipping or retry. Zero scale preserves the source values exactly while
still consuming the declared random draws.

The source target means the value before this additional stage. It may already
include noise from its original adapter; it is not automatically a noise-free
latent target. Target-dependent noise is a declared generative assumption, not
learner preprocessing.

## Classification

- `uniform-replacement`: with probability `p`, replace a label with a uniform draw
  from the complete declared vocabulary. A replacement can equal the old label.
- `symmetric-flip`: with probability `p`, choose uniformly among the other labels.
  A selected event always changes the label. Requires at least two classes.
- `transition`: apply an explicit square row-stochastic matrix; row `i` is the
  output-label distribution conditional on original label `i`. No matrix fitting
  or hidden renormalization is performed. Row sums must be within `1e-12` of one.

All class choices use the declared vocabulary, including currently absent classes.
Uniform replacement supports a singleton vocabulary. The two gated modes draw one
uniform and one replacement index per row even at probabilities zero or one.
Transition mode draws one uniform per row. Receipts distinguish the number of
selected/applied events from the number of labels actually changed.

If the source supplies mechanism probabilities `P`, observed-label probabilities
are `P @ T`, with `T` the declared/implied corruption matrix. If source probabilities
are unavailable, they remain unavailable; the implementation does not invent
one-hot probabilities from realized labels. These are privileged mechanism
probabilities for complete source inputs, not a predictive posterior conditioned
on an informative missingness pattern or on the learner's context.

## Order, transport and replay

The order is source generation → feature quantiles/measurements/encodings → mask
draw → additional target noise. In particular, `mnar-target` masks use the retained
**pre-corruption** target, and adding this stage does not alter the feature-mask
random stream. A distinct PCG64 namespace keys target draws by observation seed,
source run seed and global task ID. Both context and query labels are corrupted;
context-only corruption is not implicit.

The `r0-missing-observation-v5` receipt stores the full plan, original target origin,
source-value/probability binding, initial/final random states and event/change counts.
The output target origin is `observed-target-v1`. Source targets and optional source
probabilities live only in privileged `truth.npz`; predictor archives contain the
observed context labels. Structural scores stay in privileged truth unchanged.
`restore_observation_source` restores original targets, probabilities, inputs,
origin and identities for separate generator replay.

Loading replays the corruption and checks its complete receipt, observed targets
and probabilities. Resume also binds the requested target plan. Unrequested
feature encodings are rejected even when the v5 receipt contains other optional
stages. Existing requests without target noise omit the new empty field from run
headers and coverage manifests, preserving their identities and archive replay.

The kernel bounds targets to 20,000 rows and 1,000 classes and admits class-matrix
parameters/workspace before draws. The enclosing observation path also charges
retained feature workspace. These conservative bounds do not establish measured
peak memory for every composition or worker count.

## Examples and evidence

- `configs/generation/noisy-target-polynomial-cpu.json`: category-dependent feature
  censoring followed by heteroscedastic Student-t(3) target noise.
- `configs/generation/noisy-label-ensemble-cpu.json`: binary tree ensembles,
  pre-corruption target-dependent missingness and asymmetric label transitions.

Each CLI example saved two tasks. Independent NumPy calculations over the saved
source buffers and raw PCG64 snapshots reproduce all four observed target arrays
exactly, classification probabilities within `1e-15`, and final random states.
Focused checks also exercise zero noise, event-versus-change counts, overflow RNG
rollback, vocabulary constraints, quantile/encoding composition, tampered targets,
predictor/truth separation and guarded resume. The old four-shard notebook pilot
resumes with zero new tasks and unchanged manifest/archive bytes. Raw evidence is
gitignored at `docs/evidence/issue-30-target-noise/`.

O30-04 remains open: broader target scaling/skew/transforms, feature-dependent and
context-specific noise policies, sampled/shared severity preferences, and the
complete class-frequency/difficulty portfolio still require implementation and
evidence. This stage does not establish downstream usefulness or complete the
100M campaign qualification.
