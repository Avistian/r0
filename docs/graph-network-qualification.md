# Broad graph and network families: finite qualification join

This joins the evidence for `SPEC.G08.02` (the broad graph/network families in
accepted #28 decisions 4–7). A row identifies an implemented family, the finite
check that constrains its semantics, and the delivery/qualification boundary.
It is not a new experiment or a claim that every Cartesian combination works.
The [option ledger, #221](https://github.com/Avistian/r0/pull/221) remains the
source for paper-specific exactness, adaptations and undisclosed choices.

## Graph structure is separate from network architecture

| Accepted variety | Public construction and finite semantic checks | Boundary |
| --- | --- | --- |
| Forward, layered and growing/redirection DAGs | Topology construction and graph assembly retain ordered parents and original choices; `test_topology_graph_assembly.py`, `test_topology_hyperprior.py`, `test_topology_target_reference.py`. | Forward order is an acyclicity contract. A sampled edge law does not establish a source's private distribution of graph size or observation roles. |
| Cauchy connectivity | `CauchyGraphPrior` in `GeometryGraphRequest`; `test_cauchy_topology.py`, `test_sampled_geometry_graph.py`. | The retained Cauchy construction is distinct from degree attachment and redirection. |
| Preferential attachment | `AttachmentGraphPrior`; `test_structural_topologies.py` reconstructs degree-weight choices and explicit kernel variants. | Named r0 extension with explicit attractiveness, power, component partition and initial condition. |
| Hierarchical chain/fork/collider motifs | `MotifGraphPrior`; exact motif ports, recursive component boundaries and raw replay are checked in `test_structural_topologies.py`. | Concrete substitution and selection laws are r0 adaptations of an incompletely disclosed LimiX-2 construction. |
| Acyclic rewrites | The same motif prior retains redirect/path/bypass edge deltas, no-ops and original node identities; operation-specific edge oracles are in `test_structural_topologies.py`. | No eligible operation stays a recorded no-op; it is not a hidden redraw. |
| Disconnected, hidden/common-cause and nuisance structure | Structural components and typed observation roles compose through `TypedTopologyRequest`/`GeometryGraphRequest`; `test_geometry_structural_topologies.py`, `test_typed_topology_custody.py`. | Valid disconnected draws remain valid. Hidden/common-cause prediction is not automatically query-label leakage. |
| Typed functional/native/vector/converted graphs | `sample_typed_topology_graph`; `test_typed_topology_graph.py`, `test_typed_structural_topology.py`, `test_typed_parent_topology.py`. | These tests bind topology to actual typed mechanisms, task archives and supported policies. They do not prove every topology × converter × fitted-family combination. |

The structural contracts and exact resource reservations are documented in
[structural topologies](issue-28-structural-topologies.md) and
[their geometry integration](issue-28-geometry-topologies.md). The latter retains
five-engine/adapter and empty-prefix cases, and a byte-identical historical
Cauchy archive. Those documents contain historical outstanding-work statements;
this join supplies later evidence links, without rewriting the original results.

## All seven standalone architecture presets have finite checks

`NetworkSamplingRequest` exposes dense, individual-sparse, block-sparse, skip,
residual, irregular feed-forward and gated presets. `FrozenNetworkFunction`
also admits explicit combinations. These sample weights; they do not train a
network against generated labels.

- `test_structural_networks.py` exercises architecture equations, masks, parents,
  expert/gate behavior and frozen construction custody.
- `test_network_xavier.py` checks normal/uniform Xavier multipliers on every actual
  affine in all seven presets, including rectangular skips and gates. Its separate
  scalar/array oracle checks raw weights, biases and a dense forward equation.
- `test_network_innovations.py` checks all seven presets at zero internal noise and
  matched interventions. Fixed innovations have an independent response oracle;
  the row/block tests separately constrain original-row and ordered-slice behavior.
- `test_network_variance_match.py` and `test_network_view_pairs.py` distinguish
  independent calibration, shared population comparisons and uncontrolled masks.
  They retain tampering and preallocation refusal cases.

These are different proof dimensions. The all-preset multiplier test is not an
independent forward oracle for every nonlinear architecture. Finite tests, saved
numerical packets, archived delivery and source-law comparisons must not be added
up into a fictitious universal acceptance count.

## Retained actual-task packets and source assemblies

| Evidence | What it adds to the catalog checks | What it does not add |
| --- | --- | --- |
| [Public recipe proof map, #180](https://github.com/Avistian/r0/pull/180) | Joins public recipe transport, independent numerics and existing witnesses without treating absent new execution as missing implementation. | No single interface-count completion percentage. |
| [Observation packet, #170](https://github.com/Avistian/r0/pull/170) | 54 actual tasks over declared analytic/network sources, two seeds and three observation profiles; affine/moment/mask equations, saved/online/resume. | Not all seven architecture presets or all observation combinations. |
| [GP lifecycle packet, #175](https://github.com/Avistian/r0/pull/175), [population lifecycle packet, #179](https://github.com/Avistian/r0/pull/179) | Independent numeric and row-owned delivery checks for their explicitly enumerated source families. | Not evidence for an unlisted topology or source mixture. |
| [Initializers, #167](https://github.com/Avistian/r0/pull/167), [internal noise, #171](https://github.com/Avistian/r0/pull/171), [activation equations, #173](https://github.com/Avistian/r0/pull/173) | Numeric source components beyond archive equality. | Component agreement is not a complete paper prior. |
| [Native categories, #178](https://github.com/Avistian/r0/pull/178), [typed actual batch, #234](https://github.com/Avistian/r0/pull/234) | Typed target/feature values and actual population semantics. | Not generic proof that every probability field is an observed-feature posterior. |
| [Chain/skip topology, #227](https://github.com/Avistian/r0/pull/227), [A1 fixed profile, #235](https://github.com/Avistian/r0/pull/235), [P2 profile, #236](https://github.com/Avistian/r0/pull/236), [P1 mixture, #247](https://github.com/Avistian/r0/pull/247) | Named finite source assemblies, with their stated authored/undisclosed settings. | No imported claim of source-checkpoint or full-prior equivalence. |
| [Readout/edit packet, #248](https://github.com/Avistian/r0/pull/248), [whole-function interventions, #255](https://github.com/Avistian/r0/pull/255), [channel/calibration packet, #256](https://github.com/Avistian/r0/pull/256) | Literal causal equations, full replacement custody and saved editing/calibration identities. | No arbitrary nonlinear edit or nested policy-environment closure. |

Test filenames above are under `tests/priors/`. Their presence identifies the
reproducible check; final execution status belongs to the exact combined-head
verification receipt, not this source-inspection document. No new timing, seed
count, peak memory or PASS result is asserted here. No cloud/training ran.

## Qualification decision

The accepted broad catalog has concrete separate implementations and finite
semantic/delivery evidence. This join closes the missing mapping between those
proof dimensions for `SPEC.G08.02`; it does not certify every family composition.
Named richer A1/LimiX/MITRA profile packets retain their own delivery status in
#221. Source-undisclosed architecture/range/mixing laws stay undisclosed.

Structural variety alone is not useful learning difficulty. Use the fixed
[usefulness protocol, #186](https://github.com/Avistian/r0/pull/186), its independent
controls and fresh task screen. Downstream comparative training, cross-prior
model-transfer matrices, hosted throughput and a production-scale campaign remain
separate and unmeasured here. UI/interactive presentation remains #126.
