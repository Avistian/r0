# Ordered observation sequences

`ObservationSequence` and `observe_sequence` compose explicitly ordered typed stages:
measurements, support moments, quantiles, query shifts, latent confounding, column
encoding, target transformations/noise, masking and imputation. These are authored
r0 observation controls; the API does not assert a paper-defined composition law.

Each stage consumes the preceding output and current feature schema. Repeated
stages are allowed. Encoding updates the schema immediately; a later continuous
transformation on that encoded column rejects. Context-fitted transformations use
only the original context indices in the current stage's values. Query rows do not
contribute calibration statistics. Confounding remains regression-only.

There may be zero or one mask stage and at most one immediately following
imputation stage. Without masking, the envelope retains an all-false mask and
zero mask probabilities; no implicit stochastic stage is inserted. Subsequent feature transformations require complete imputation;
partial imputation can terminate feature processing. Target-only stages can follow
masking. Missing values are never secretly replaced with privileged original values
for downstream calibration. Target-driven masking explicitly uses the original
numeric targets even if earlier stages changed the observed targets. A latent mask
requires its original-row driver and explicit provenance.

The versioned `r0-observation-sequence-v1` receipt retains ordered stage controls,
input/output bindings, schema transitions, calibration receipts and RNG snapshots.
Stochastic occurrences have distinct PCG64 streams keyed by fixed-width encodings
of the observation seed, source seed, task ID and stage index. Reordering stages
therefore changes both the sequential computation and occurrence addresses; this is
an explicit r0 policy. Replay and source restoration reject corrupted receipts,
tensors or identities. Existing missing-observation v1–v11 paths remain separate.

Public `explain_generation` validates the observation and original source before
showing the ordered stages. Missing cells appear as null, not an invented finite
value. This requires replay support for the underlying source recipe.

Multiple mask applications, general transformations with partially missing inputs,
automatic sampled composition laws and measured joint-regime coverage remain open.
No downstream model benefit is established.

`generation.OrderedObservationRequest.from_sequence(sequence, seed=...)` binds
the same pipeline to `RunRequest.observation`. JSON accepts the readable `sequence`
object or its canonical `sequence_json`, never both. The version is
`ordered-observation-request-v1`. Offline CLI generation, resume and online streams
all use the same adapter. Literal latent row drivers carry a request-bound
provenance digest so changing driver values invalidates resume matching.

The bounded CPU example is `configs/generation/ordered-observation-cpu.json`:

```sh
r0 generate --config configs/generation/ordered-observation-cpu.json --out /tmp/ordered-observation
```

Rerunning with the same output directory resumes verified tasks. The example has
no mask stage; an all-false transport mask is explicit and adds no stochastic stage.
