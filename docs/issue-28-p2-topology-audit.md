# P2 graph-option delivery audit

This maps the five `P2.graph` entries in the
[retained source inventory](research/0028-source-options-01.json), inspecting
implementation base `5c13693`. It audits existing source-qualified contracts;
it is not a new source extraction or proof of the paper's complete prior.

| ID | Executable path | Qualification |
| --- | --- | --- |
| P2.graph.01 | `sample_causal_graph` redirection; `sample_topology_hyperprior` retains predecessor choices and redirect uniforms | A rooted-tree reconstruction per component. Every nonroot has one parent. It does not reproduce an undisclosed density-changing DAG algorithm. |
| P2.graph.02 | The same APIs with `components=1` | Connected undirected structure, with all directed edges ordered cause-before-effect. Selected features need not cause the target. |
| P2.graph.03 | The same APIs with multiple components | Disjoint trees in balanced contiguous spans. Allocation is an explicit r0 choice. No cross-component edges or connectivity retries. |
| P2.graph.04 | `TopologyHyperprior` log-size draw with floor, ceil or nearest-even rounding | Bounds and rounding are caller declarations; `FixedSizeTopologyHyperprior` is separate and consumes no unused size draw. No uniquely specified paper rounding is claimed. |
| P2.graph.05 | Gamma shape/rate draw with `gamma-odds-r0` or `gamma-exp-r0` probability transform | Both bounded probability transforms are named reconstructions. Neither is asserted to be the undisclosed original conversion. Invalid/underflowed draws reject atomically, without retries. |

The [core contract](issue-28-topology-hyperpriors.md) describes exact laws and
admission. These are usable in generated datasets, not only construction records:
`HyperpriorGraphRequest` attaches authored templates;
`JointHyperpriorGraphRequest` samples mechanisms; `TypedTopologyRequest` and
`TypedParentTopologyRequest` support functional, native scalar, native vector and
converted families. Their own source, geometry, fitting and resource restrictions
still apply. See [typed parent composition](issue-28-typed-parent-topology.md).

## Retained execution evidence

`scripts/verify_topology_hyperprior.py NEW_DIRECTORY` runs a fixed 60-case matrix:
five RNG engines, both Gamma transforms, component counts 1/2/3, and two seeds.
It samples log-size between log(6) and log(24). An independent undirected traversal
checks realized connected components against the retained spans. A separate
ancestry-depth calculation checks emitted scores using constant root 2 and edge
multiplier 1.25. Each task is saved, loaded, reconstructed and regenerated;
inputs, scores, labels and support/query indices must match exactly on replay.

Each full recipe is retained before task generation. Every attempted case gets a
JSONL record, including any failure; no failed case is retried or discarded. The
destination must be new. These deliberately constant-root verification tasks
are not a proposed training distribution or evidence of predictive diversity.
The utility's bounded matrix is not a throughput benchmark.

Run using the repository's configured verification environment:

```sh
python3 scripts/run_check.py python scripts/verify_topology_hyperprior.py \
  docs/evidence/new-p2-topology-census
```

The current run is retained in ignored `docs/evidence/issue-28-p2-topology-census/`;
all **60 cases passed**, including all 60 saved-task replays. Its summary reports
the implementation base `5c13693`. The census utility was added in this audit;
that base identifies the unchanged generator code, not a previously committed
version of the utility. Focused tests
in `test_topology_hyperprior.py`, `test_hyperprior_graphs.py`,
`test_joint_hyperprior_graphs.py` and `test_typed_parent_topology.py` separately
exercise literal draw oracles, rounding, rollback, strict decode, and downstream
envelopes. Their log is retained under `issue-28-p2-topology-checks/`.

## What this does not close

All five options have executable scoped paths. The unexplained density claim,
original Gamma probability conversion and full source joint sampling distribution
remain qualified; adding an invented edge law would not resolve source fidelity.
Broader P2 mechanisms and the remaining #28 inventory require their own audits.
Full-suite checks, independent review and 100M-scale qualification remain separate.
