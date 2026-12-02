# Generate with I2 graph proposals

The I2 proposal envelope samples a node count, directed Cauchy graph and
observation groups before materializing a mechanism. Optional predictability
filtering retains rejected proposals and the accepted proposal in the recipe.
The named-choice context persists across proposals, including shared Beta
preferences. This implements the I2 proposal law with r0's existing geometry
mechanisms; it is not a claim of complete GraphSCM reproduction.

Run a small CPU example, then repeat the same command to resume:

```bash
r0 generate --config configs/generation/i2-proposed-geometry-cpu.json --out /tmp/i2-pilot
```

The example generates two 16-row regression datasets, with node counts from
2 through 6, Gaussian roots, linear functions and an authored graph offset.
These tiny settings verify operation; they are not the broad production mixture.
Controls contain the complete `I2GeometryRequest`, rather than hidden defaults.
Available geometry function families include linear, quadratic, random-feature
GP, tree, discretization, elementwise, MLP and product mechanisms. Root families,
widths, task controls and resource limits remain explicit in that request.

`tabicl-i2-geometry` construction addresses four separate streams by construction
seed, episode seed, task ID and role: named choices, raw choices, calibration and
mechanism fitting. Supported NumPy engines are PCG64, PCG64DXSM, Philox, SFC64 and
MT19937. Exact replay requires the pinned source and compatible environment.
Changing worker count or resuming does not change those stream addresses.

The same request can be used with `OnlineDatasetStream`, or as a stratum of a
`CoveragePlan` and `OnlineCoverageStream`. Planning 100M identities does not
construct those mechanisms in advance. See [online coverage](generation-online-coverage.md)
for quotas, acknowledgement, checkpoint and distributed-rank semantics.

## Acceptance and replay

Graph predictability filtering is disabled by default in the proposal API.
The example enables it. A finite proposal cap is an explicit r0 resource
extension to the source proposal procedure. Exhaustion is retained in the
low-level sampled envelope, without fitting a mechanism or generating a table.
Trying to emit an exhausted envelope raises `I2ProposalExhaustedError`, carrying
its validated envelope, seed and task ID; it never fabricates a training table.
For direct `tabicl-i2-geometry` requests the CLI writes the complete exhausted
envelope to an atomic JSON sidecar and appends its path, byte count and SHA256 to
the failed-candidate event. Accepted envelopes retain their rejected prefixes.
Resume and coverage inspection verify both retained proposal custody and the
original request binding before counting the candidate as already failed.
`generation.verify_failure_evidence(event, failure_log_path, request)` returns the
validated exhausted envelope. Missing sidecars, changed hashes and rehashed
proposal mutations fail verification; a summary cannot substitute for a missing
failure event. No mechanism is fitted for an exhausted candidate.

Direct I2 runs reserve half the remaining post-metadata storage for failure
sidecars before admitting archive bytes. The reserve grows with `max_bytes`;
there is no fixed per-candidate sidecar ceiling. Evidence larger than the remaining
reserve stops with `STORAGE_LIMIT`, leaving that candidate pending instead of
recording an unverifiable terminal failure. Increase the configured budget in a
fresh output directory (existing run configuration remains immutable). Serialization
uses admitted envelope metadata and a bounded streaming encoder; the encoded byte
limit is not a strict RSS guarantee. Non-I2 failures retain their old event format.
Categorical outer selection uses a separate versioned payload described in
[categorical I2 exhaustion evidence](issue-30-nested-i2-failure-evidence.md).
Nested categorical-within-categorical mixtures remain unsupported.

Graph acceptance does not establish statistical dataset quality. Source
acceptance accounting therefore remains unassessed for this recipe rather than
equating graph eligibility with the TabICL whole-dataset acceptance test.

Frozen decoding and inspection use retained mechanisms and raw evidence;
they do not refit tree or other learned mechanisms. Retained source evidence,
calibration inputs and mechanism parameters are checked for consistency.
Parent-conditioned and pipeline geometry envelopes are not accepted by this
particular wrapper; their existing generator paths remain separate.

Targeted checks cover all five engines, eight function families, four root
families, rejected prefixes, exhaustion, rollback, tampering, saved archive
roundtrips and task-addressed CLI resume. These checks do not measure downstream
training benefit or 100M throughput.
