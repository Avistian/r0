# Explicit community-based variable selection

`CommunitySelectionPlan` closes the named algorithm gaps `OP.selection.04` and
`OP.selection.05` through existing public `select_diverse_columns`,
`select_diverse_observations`, and `select_diverse_network_observations` interfaces.
The saved plan has version `community-selector-r0-v1`; legacy selector records
remain unchanged. This is an explicit r0 adaptation, not recovered O'Prior defaults.

[O'Prior §2.1](https://arxiv.org/html/2605.18971v2#S2.SS1) names Leiden/Louvain but
leaves graph construction, resolution, representatives and ties unspecified.
The clean-room implementation follows the CPM formulation and algorithms A.1/A.2
in [Traag et al.](https://arxiv.org/html/1810.08473v3#A1). Louvain performs improving
moves then aggregates communities. Leiden uses a neighbor queue, stochastic
well-connected refinement, and aggregates the refinement while retaining the
coarse partition as initialization. One completed iteration does not establish
asymptotic optimality or global optimality. No third-party implementation is copied.

## Authored numerical contract

Independent synthetic calibration rows define absolute Pearson similarity between
continuous candidate channels. Constant channels have zero incident weights and
remain candidates. Edges at or below `edge_threshold` are removed; diagonals are
zero. Retain the finite computed weights, including ordinary floating-point
roundoff, without silently clipping or changing the graph. Native category codes
are rejected because code spacing does not define this similarity.

The CPM objective sums internal undirected edge weights minus
`resolution * size * (size - 1) / 2` over communities. Aggregation retains original
node masses and all edge weights. Moves strictly improve that objective; exact
move ties follow communities' original-node order, with a new singleton last.
Seeded visitation and Boltzmann refinement temperature are explicit settings.
The node/level limits reject with no partial result, retry or fallback selector.

Order final communities by their smallest original candidate index. Rank members
by descending internal weighted degree, then original index. Select round-robin
across these lists until the requested number is reached. The community count
need not equal the output count: the retained partition is never silently forced
to have that size. Existing roles assign target slots first, then feature slots.

Retain calibration, graph, partitions, refinements, selected indices, CPM quality,
visit count, means and L2 norms. Decoding replays the full source/calibration and
rejects altered selection records. No episode/query values or labels enter the
selector. Changed query row counts preserve the selection. This is generator
selection, not a claim of useful downstream training data.

Bounds precede calibration: at most 128 candidates, 1,024 calibration rows,
16,777,216 correlation multiply cells and 67,108,864 visit-by-candidate-squared
work units. Enclosing admission reserves graph and partition metadata. These are
explicit conservative admission bounds, not measured operating-system RSS.

## Run and inspect

```sh
r0 generate --config configs/generation/leiden-observations-cpu.json --out leiden-tasks
r0 generate --config configs/generation/louvain-observations-cpu.json --out louvain-tasks
python scripts/run_check.py python scripts/community_selection_walkthrough.py --out /tmp/community-proof
```

The retained [receipt](examples/community-selection/report.json) covers four
actual tasks: independent scalar correlation and CPM calculations, saved/online
identity and zero-new-task resume. No task was acknowledged as trained.
Public tests include two orthogonal correlated pairs plus a constant channel,
query isolation, strict archive tamper rejection and bounded refusals. The paper's
Appendix C.2 greedy trap has retained quality 1.4 after rescaling, although a
partition of quality 1.5 exists; the test also verifies a genuine refinement.
