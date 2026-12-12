# Replay the wider comparison

Use the [paired experiment](../joint/run.md), including W, O, S and UP,
and the same offline, single-thread environment. Use the already present
l069-source files under LAB_CACHE. Their hashes are pinned in joint_real.py.
The following commands target an empty set of shape subdirectories.
No access to protected evaluation or remote datasets is needed.

```bash
set -eu
export PYTHONHASHSEED=0
python "$S/wide_joint.py" "$UP" "$O" 0 12
python "$S/shape_joint.py" "$UP" "$O" 0 12
for j in $(seq 0 11); do
  python "$S/volume_joint.py" "$O" "$W" "$j"
  python "$S/joint_real.py" "$O" "$W" "$LAB_CACHE" "$CACHE" "$j" regular
  for method in wide_score shape_screen; do
    python "$S/$method.py" "$O" "$W" "$j" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
  done
done
python "$S/shape_lock.py" "$O"
python "$S/wide_joint.py" "$UP" "$O" 12 48
python "$S/shape_joint.py" "$UP" "$O" 12 48
for j in $(seq 12 47); do
  python "$S/shape_confirm.py" "$O" "$W" "$j" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
done
python "$S/shape_decision.py" "$O" "$O/shape-decision.json"
```

For the first development snapshot, generate only block 0 with first
and end arguments 0 and 1. Stop before freezing. Compare cross0/37200.csv
and cross0/37210.csv with pilot.json at the 60,9,12,12 key. The first
launch pipelined jobs and used separate directories for independent arms.
Keep failures in place. Record partial comparisons separately.

## Predeclared interpretation

The first 12 blocks determine the recipe using only synthetic primary
and lower-tenth support on 24 development references. Require all four
types of supplement and rank by pass count, worst margin and mean
margin. Freeze an exploratory breadth variant as well. If the best
misses a floor, retain that failure. No open-data score selects a recipe.

The initial reserved check uses blocks 12–14, six references paired
across three inventories. The full check uses blocks 12–47. Show both.
An early pass is provisional. For each block, reopen all proposed source
arrays and check the pinned upstream commit, seeds, byte hashes, identities,
acceptance and source timing. Compare matched synthetic and external
scores against native and report candidate 6 separately.

For the pooled CPU decision, require all synthetic floors, requested
shares, 1,000 or more deliveries per profile and median upstream generation
at most 0.75 seconds per block. Require positive mean gains on CC18
and combined TabArena refined metadata, positive classification gain
on actual contexts and nonnegative regression gain, including individual
nonnegative means on California and house. These explicit interpretation
choices are research criteria. Gains on actual tables are differences in
hits per 100 contexts. Report small differences and failed panels. No
such result establishes a production GO, reconstructed I2 speed, public
API delivery or a better learner. The 1,200-draw experiment is separate.
