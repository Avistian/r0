# Observation hyperprior sampling and resumable runs

This r0 component adds retained observation-regime and scalar-control draws for
O30-02/03/05. It reuses the existing strict observation operators. It is not a
claim that a paper used this observation mixture or that all of G01 is complete.

The public functions and records are exposed through `r0.modules.generation`:

- `ObservationRegime` names a JSON observation-request template and parameter priors.
- `ObservationHyperprior` retains an ordered regime list and explicit selection
  probabilities. They must sum to one; no normalization or balancing is inferred.
- `ObservationParameterPrior` identifies one numeric scalar draw and one or more
  existing control paths receiving its value. A path is a tuple of field names
  and nonnegative array indices, such as `("plan", "probability")`.
- `sample_observation_request(prior, rng=...)` validates every template, selects
  one regime, samples its controls once, and returns the compiled
  `ObservationRequest` plus `SampledObservationRegime` receipt.
- `sampled_observation_from_json` replays the complete draw receipt;
  `observation_request_from_sample` recompiles its exact realized request.

`sample_observation_regime` is the lower-level JSON-control sampler. It validates
sampling structure, paths and numbers but does not compile the physical observation
schema. Use `sample_observation_request` for validated observation requests.

## Laws and dependence

Scalar controls reuse `priors.NetworkScalarPrior`: fixed, explicit discrete
choices, inclusive integer uniform, uniform, log-uniform, and the two named
truncated-normal/log-uniform hyperlaws already used by the network sampler.
Offsets and declared rounding retain that scalar law's existing meanings. Reusing
these primitives for observation regimes is an r0 extension, not peer-checkpoint
reproduction. The receipt retains the resolved mean/scale, quantiles, unrounded
values, final values, raw draws, and initial/final generator snapshots.

There are two distinct forms of shared preference:

1. Several paths on one parameter receive the **same realized value**. For example,
   missingness probability and a declared corruption probability can share one draw.
2. Separate parameters with the same nonempty `preference` name share one resolved
   scalar hyperlaw, then draw independent conditional values. They must declare
   identical priors. For the TNLU laws this shares the sampled mean and scale;
   sharing a deterministic uniform law does not induce extra dependence.

Without a preference name, each parameter resolves its own hyperlaw. Selecting a
regime also couples its declared mask, measurement, target and type choices.
Regime probabilities can deliberately oversample a rare regime; they do not promise
that a finite batch realizes that rate or impose a quota. Zero-mass regimes remain
in the declared inventory and still undergo template validation.

Sampling reads no task rows, query labels, predictions or latent values. It cannot
change recipe identity seeds or supply latent provenance: top-level `seed`,
`latent`, and `latent_provenance` are excluded from parameter paths. Numerical
controls in other supported observation stages are addressable. Explicit fields
must already exist in the template; a missing optional value is not invented.
Integer placeholders accept only exactly integral, representable results. There
is no implicit cast/truncation from a nonintegral draw.

## Failure and resource contracts

Invalid templates fail before selection. Invalid realized combinations fail after
the single draw, with the caller RNG unchanged; they are not silently retried or
clipped into a valid region. Source-table compatibility still needs the ordinary
observation operator checks when the compiled request is applied to a task.

The sampler bounds regimes to 128, parameters per regime to 64, paths per parameter
to 256, and total paths per regime to 1024. Paths have depth 2–8. A template is at
most 256 KiB, the complete prior 16 MiB, and a retained sample 32 MiB. The raw ledger
has explicit draw/number/workspace limits. These are sampler limits, not a claim
about runtime memory for applying the selected observation pipeline.

## Per-task generation and archive replay

Set `RunRequest.observation` to `SampledObservationRequest(prior, selection_seed=91)`
to select a new regime and controls for each source task. Selection uses a separate
NumPy stream keyed by selection seed, source seed and global task ID. It never
selects based on query labels. Existing fixed observation requests and their
archive identities remain unchanged.

The v11 observation archive embeds the full draw receipt, selection seed and
underlying observation version. Loading checks draw replay, source identity and
agreement with applied stage controls; ordinary stage replay checks the resulting
arrays. Source restoration removes the entire observation layer. Resume compares
the complete requested prior, including unselected regimes, before skipping saved
tasks. Coverage-plan JSON supports the same sampled request.

Run the small CPU example through the ordinary CLI:

```bash
uv run r0 generate --config configs/generation/sampled-observations-cpu.json --out /tmp/r0-sampled-observations
```

Repeat the command to resume without generating completed tasks. The example
samples polynomial source mechanisms and four mask regimes, with shared sampled
missingness/target-noise severity. Eight tasks demonstrate the workflow; they do
not guarantee all four regimes or establish statistical coverage. Exact regime
quotas require explicit campaign strata rather than probabilistic selection.

Simulator-derived latent drivers can now be selected in regime templates; see
[simulator driver custody](issue-30-simulator-drivers.md). A complete observation
composition campaign and hosted Colab verification remain unfinished. This
integration does not establish whole-generator acceptance.

Focused verification independently reconstructs regime/scalar draws across five
NumPy engines, both TNLU laws, shared-value and shared-law semantics, exact integer
controls, replay tampering, invalid paths, and RNG rollback on schema failure.
This is component verification, not whole-generator acceptance or measured coverage
of every observation combination.
