# Paper and specification coverage after the implementation follow-ups

The [723-record ledger](research/issue-28-30-semantic-coverage/summary.json)
reconciles the original paper options and accepted specification anchors with
actual public components, retained numerical/source checks, and proposed PRs.
Every original ID, option, source link, disposition and note is preserved.
This replaces neither the accepted requirements nor the historical frozen
navigation snapshot. It adds semantic implementation dispositions.

The implementation baseline is `4a5083c`. Later delivered work is explicitly
identified as a proposed PR or immutable commit; publication is not merging.
The sibling L1/L2 draft is retained as author inspection. Published PRs219,222
and225 supersede only their stated component scopes; source equivalence remains
qualified. The ledger does not update automatically when unrelated
files change.

| Status | Records | Meaning |
| --- | ---: | --- |
| `implemented_verified` | 557 | Stated component has finite retained evidence; whole requirement and full source assembly remain qualified. |
| `implemented_unverified` | 129 | Implemented component or authored construction exists; specified assembly, source or operational evidence is incomplete. |
| `missing` | 1 | Required capability is not yet delivered in a published reviewable change in this snapshot. |
| `source_undisclosed` | 14 | Source law/catalog is undisclosed; no silent substitute. |
| `outside_scope` | 22 | Accepted temporal, learner, real-data or training boundary remains separately owned. |

These are requirement records, not distinct generators or a completion
percentage. A `verified` component does not imply a verified sampling law,
complete paper reproduction, independently accepted whole requirement,
hosted throughput, or useful foundation-model training. All whole-requirement
acceptance remains `PENDING`; downstream foundation-model training remains
`NOT_MEASURED`.

## Remaining concrete implementation work

| Records | Capability | Owner and current boundary |
| --- | --- | --- |
| `I2.node.13` and typed composition | Accepted proposals plus typed converters plus actual-batch/later-pass lifecycle | Issue28; numeric actual batches217 and typed independent-population continuation224 are separate deliveries. |
| `K1.boundary.08` | Declared-state posthoc target recomputation | Issue28; retain its changed-mechanism versus label-measurement distinction. |

Published PR223 supplies the independently calibrated edge-noise adaptation;
PR222 supplies the declared-origin support-quantile target adapter; PR225 supplies
explicit global numeric dataset-geometry laws. Their exact remaining source
qualifications are retained in the corresponding records.

The 129 unverified records also retain their specific assembly and qualification
work. For example, the finite named TabForest companion fixture in PR226 does not
establish source-equivalent companion and outer-profile laws; published Mitra2
role weights do not establish the caller's source-equivalent generators. Source-undisclosed laws remain distinct
from missing code. Temporal/group boundaries assigned jointly with issue39 are
not replaced by IID feature convolutions or ordinary query shifts.

PR227 now supplies the source-conditional chain/skip topology law, with25 literal
cases and two saved/online constructions; its node-count distribution remains
undisclosed. Twenty authored R0 extension records now link inspected existing
literal/scalar/NumPy checks and retained numeric walkthroughs instead of generic
pending text. The [inspection receipt](research/issue-28-30-semantic-coverage/existing-extension-evidence.json)
records exact files and scope; no new runtime campaign was performed for that
reconciliation. Readout and broad edit portfolio qualifications remain explicit.

## Reading and checking the snapshot

```sh
python3 scripts/check_semantic_source_coverage.py
python3 scripts/check_semantic_source_coverage.py --id SPEC.A06.01
python3 scripts/check_semantic_source_coverage.py --id M2.mechanism.01
```

The checker verifies exact inventory preservation, unique IDs, scope references,
status counts and required qualifications. It performs no numerical experiments,
path-based semantic acceptance or source-equivalence judgment. Each CSV points
to one retained `scopes-*.json` entry containing actual interfaces, component
scope, evidence, remaining work, owner, implementation reference and source
qualification. [Provenance](research/issue-28-30-semantic-coverage/provenance.json)
identifies source-ledger hashes and commit snapshots; later overlays name their
own published commits in their scopes.

Notable distinctions preserved include actual Fourier-derived activation wiring
versus generic GP-family availability; fit-row versus unseen-query tree occupancy;
full-batch source conversion versus support-only rank fitting; original-source
probabilities versus a changed label-conditioned shortcut joint distribution;
and archive/online identity versus actual optimizer consumption.
