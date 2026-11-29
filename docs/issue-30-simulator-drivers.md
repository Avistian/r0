# Simulator-derived missingness drivers

`generation.SimulatorObservationRequest` resolves an original-row simulator channel
for each source task and supplies it to the existing latent-MNAR observation
pipeline. It accepts a `SimulatorDriver(node, channel)` and a JSON observation
template containing an `mnar-latent` plan. The template can include the existing
measurement, encoding, target, imputation and support-fitting stages. Authored
latent vectors/provenance are rejected in this policy.

The address uses the simulator trace stage IDs already exposed by
`priors.explain_generation`. A `root-0` channel is an original root draw;
`function-0` is a structural equation output; `readout-0` is a functional node's
post-pipeline readout. These are distinct quantities. A channel need not be
statistically independent of observed features or targets. Selecting an internal
stage does not itself prove that it is unobserved: choose an unexposed stage/channel
when the experiment requires a hidden cause. Direct `inputs`, `targets` and
adapter `signal` addresses are rejected.

## Source and row custody

Replay runs once over all original rows and retains only the selected driver
channel (plus observed channels needed for source validation). It does not rerun
the graph in sixteen-row inspection chunks. The receipt binds the descriptor,
source/episode IDs, complete recipe and mechanism fingerprints, row count,
original row order and exact driver values. This is reproducible source custody,
not a cryptographic signature from an external authority.

The reserved `simulator-driver-v1:` provenance namespace triggers archive-level
validation. Loading restores the retained original source buffers and reconstructs
the driver; changed values, reordered rows or mismatched source provenance fail.
The driver is kept in privileged observation truth, not added to learner features.
Manual vectors with ordinary descriptive provenance remain explicitly manual.

The normal run header retains the complete policy. Resume rejects changed
addresses or templates. Coverage plans preserve the policy through JSON. For
one-source composition, `bind_simulator_observation(source, driver, template)`
returns the existing frozen `ObservationRequest`; do not reuse that bound vector
across independently generated source tasks. `extract_simulator_driver` and
`validate_simulator_driver` expose extraction and replay separately.

## Supported execution and limits

Current dispatch covers functional graphs and their sampled functional/parent/
topology/geometry/hyperprior envelopes; native scalar/vector graphs and sampled
native envelopes; converted graphs and their sampled envelope; standalone frozen
networks. Other envelopes, population/intervention paths, GP-specific traces and
plain analytic families fail explicitly rather than substituting an observed
column or target. Extending these paths remains part of the generator queue.

Extraction requires an unobserved CPU source, at most 20,000 rows, a finite scalar
channel and caller-owned causal limits. Existing simulator admission still applies.
This path reconstructs the source during validation; no production throughput or
100M feasibility is claimed. Combining simulator-driver policies with sampled
observation-regime policies remains to be integrated; they currently occupy
separate `RunRequest.observation` alternatives.

## Example

```bash
uv run r0 generate --config configs/generation/simulator-mnar-cpu.json --out /tmp/r0-simulator-mnar
```

Repeat the command to resume. The example uses an unexposed second channel of a
functional root with an explicit latent-MNAR slope. It illustrates source binding,
not a paper-specific default or a diversity guarantee.
