# Structural report over retained fitted-backend packets

The read-only postprocessor accounted for **90 requested cells, 90 reported and
zero failures** from the #157 native-backend compatibility packet. It traversed
660 retained trees on their original fitted-population inputs, without generating
tasks, refitting estimators or rerunning the native comparison.

All 1,741 requested split-boundary probes were eligible and crossed leaves.
There were zero empty leaves on these fit rows. This is expected to differ from
unseen-row occupancy and from the [direct forest report](issue-29-tree-diversity.md),
which retains empty leaves. Neither result proves production diversity.

The report distinguishes float32 input conversion with sklearn's `<=` comparison
against float64 thresholds from XGBoost's float32 strict `<` rule. Boundary pairs
use adjacent representable float32 values on the actual two sides of each rule.
The focused test distinguishes equality routing and thresholds that lie between
representable values; another rejects cyclic serialized trees.

[Summary](examples/fitted-tree-structure/summary.json) binds the source packet's
hash manifest and this postprocessor. Per-cell measurements retain all expected
backend × output × schema × resampling denominators, requested depth, realized
node depth bins, leaf counts, entropy, empty leaves, split-feature use and boundary
counts: [DT](examples/fitted-tree-structure/dt.csv),
[ExtraTrees](examples/fitted-tree-structure/extra_trees.csv),
[RF](examples/fitted-tree-structure/rf.csv),
[GBDT](examples/fitted-tree-structure/gbdt.csv),
[XGBoost](examples/fitted-tree-structure/xgboost.csv).
Each leaf has a unique path, so empirical path entropy equals leaf entropy here.
The underlying matrix has fixed requested depth two, not a depth-distribution sweep.

```sh
python scripts/run_check.py python scripts/tree_diversity/fitted.py \
  --source /tmp/tree-compatibility-packet --out /tmp/fitted-structure-new
```

First create the compatibility packet using the verifier in
[#157](https://github.com/Avistian/r0/pull/157), or supply the retained local packet
`/tmp/issue29-matrix-reviewed-final`. The postprocessor verifies hashes of each
retained frozen graph and original result and requires the original native result
to be PASS. A modified or missing cell remains FAILED in the explicit 90-cell
manifest; successful cells do not erase it. JSON file admission is bounded at
8 MiB per consumed file. The report directory retains full independent paths,
per-split probe inputs and routes, and original result records including phase
costs. The retained observation is `/tmp/issue29-fitted-structural`.

This is new structural accounting over existing evidence, not fresh native
verification. It complements native parity, saved replay, failed-draw accounting,
sibling disagreement and function signatures already retained in #157. No change
to production generation, source laws or task filtering follows. Source fidelity,
unseen-query occupancy and whole-family parameter coverage remain qualified.
