# Conditional MITRA-v2 chain and skip topology

`ChainSkipGraphPrior(nodes=5)` implements the graph law stated in
[MITRA-v2 §2.3](https://arxiv.org/html/2609.04540v1#S2.SS3): each non-root node
has its immediate predecessor as a parent, and every earlier candidate parent
is independently included with probability 0.4. The caller chooses a node count
from three through seven. The paper does not disclose its distribution over
these counts, so the API does not invent one. Other explicit skip probabilities
are authored controls, including pure-chain and complete-forward-DAG limits.

This completes the conditional topology component of `M2.mechanism.01` and
`SPEC.G07.01`. It does not certify the full Hybrid SCM mixture, dimension laws,
mechanisms, observation policy or paper training distribution.

The prior uses the existing `StructuralGraph` transcript: one retained binary
categorical decision per optional edge, even at probabilities zero and one;
mandatory chain edges consume no draws. Each record binds the two probability
masses and RNG state. A malformed transcript or changed graph fails validation.
Resource admission bounds geometry and raw probability metadata before geometry
construction; failed draws roll back the RNG. Existing topology versions and
sampling schedules are unchanged.

`GeometryGraphRequest` and `StructuralTopologyRequest` accept the new prior.
The ordinary geometry parent/pipeline composition paths use the same topology
union. Fresh per-task generation uses `chain-skip-geometry` construction,
including the public [two-task config](../configs/generation/chain-skip-cpu.json).
Existing frozen recipe replay, saved runs, online delivery and resume apply.

Run `scripts/chain_skip_walkthrough.py --out /tmp/chain-skip-demo` through
`scripts/run_check.py python`. The retained [receipt](examples/chain-skip-topology/report.json)
contains 25 independent scalar topology constructions across all five admitted
node counts, plus two real per-task saved/online/archive-replayed tasks and a
zero-new-task resume. Individual edge decisions and parent sets are retained in
five bounded case files. Focused checks additionally cover probability endpoints,
nonfinite controls, tampering and preflight/midstream failure rollback. Exact
conditional finite decisions are evidence of this component; node-count/source
profile equivalence and downstream training remain unverified.
