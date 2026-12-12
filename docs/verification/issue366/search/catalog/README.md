# Does adding the original 48 families help?

> **Update** See the [weighted comparison and fresh repeat](../weighted/README.md) for the current fallback.

**Yes, selectively.** [plus6](best.json) improved classification coverage and
both probe pattern coverages on this panel. It cost about 38% more worker time
per delivered episode. Adding all 48 at once raised cost and missed all four
quality floors. Keep the earlier [incumbent](incumbent.json) for comparison.
Neither recipe demonstrates transfer or qualifies the reconstructed I2 path.

| Original families added | Scored | Delivered | Clf / reg coverage | Clf ET | Weak clf | Probe coverage clf / reg | Worker s per delivery |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | 1,200 | 1,149 | 84.6 / 88.4% | 798/800 | 1/800 | 59.9 / 73.8% | 0.456 |
| **6** | 1,198 | 1,136 | **86.3 / 86.8%** | **788/798** | **7/798** | **66.0 / 77.3%** | **0.628** |
| 12 | 1,196 | 1,124 | 84.98 / 83.8% | 779/797 | 14/797 | 66.1 / 79.1% | 0.710 |
| 18 | 1,194 | 1,120 | 82.8 / 84.1% | 776/795 | 15/795 | 66.1 / 78.5% | 0.719 |
| 24 | 1,192 | 1,111 | 82.6 / 83.8% | 770/794 | 19/794 | 66.0 / 79.5% | 0.769 |
| 48 | 1,190 | 1,010 | 77.8 / 74.2% | 700/792 | 72/792 | 59.2 / 83.1% | 1.638 |

[Standings](standings.json) · [Discovery by family](rank.csv) · [Fresh family results](families.csv) ·
[Shapes](shapes.csv) · [Full profile metrics](profiles.json) · [Probe patterns](behavior.json) ·
[Replay](replay.json) · [Sensitivity](sensitivity.json)

## Reading the result

- All variants proposed 1,200 tasks. The augmented graph core kept 624 positions.
  Each included family replaces one randomly ordered supplemental position per
  task/width stratum, 12 per family. No failed position is backfilled. For all
  48, this displaces every previous supplement. The six additions are attachment
  graphs, pruned soft trees, pipeline graphs, tree graphs, quadratic graphs and
  fitted decision trees. The resulting 13 families are detailed in replay.json.
- Of 1,198 materialized winner tasks, all observation IDs and gate decisions
  reproduced. Two retained errors were a tree graph resource refusal at 253 and
  an attachment preference draw limit at 443. Their earlier refusal receipts
  were checked without rerunning failed generation.
- Matched accepted samples have 546 classification and 302 regression tasks.
  The winner covers four of nine local CC18 cases against six for independent
  native. Median classification feature coverage over 100 resamples was 85.2%
  vs 86.1% for the incumbent. Its official comparison win is sensitive to
  subsampling. Report both. Probe coverage measures predictive difficulty as
  in the [original challenger report](../README.md). These diagnostics do not
  change the ranking rule or establish real-data superiority.
- Timings sum raw and postprocessing wall seconds for the selected addresses.
  They exclude the audit probes and unused bank positions. Concurrent local
  jobs make small cost differences uncertain.

## Discovery and independent replay

Use the [setup](../../run.md) with the original packet R and the previous
[narrow panel B](../run.md). Fresh directory F must be separate. Discovery used
all 1,152 original control addresses with argmax when probabilities were present.
It retained native outputs otherwise, preserving each family's own features.
The original 554 accepted tasks became 856. Classification passes rose from
248 to 550 of 761 and weak cases fell from 331 to 163. No learner ran.

Rank each family using its 24 attempts. Count previously missed native anchors
hit by its accepted features or probe scores. At each step count only additional
hits, add acceptance and classification pass bonuses and subtract weak,
failure and log-time penalties as specified in portfolio.py. The two hit
columns are individual gains before accounting for overlap. Preserve each
rank and the original failures. A low rank can mean redundancy with a prior
selection. Twelve or 24 examples per family do not prove a global ordering.

```bash
S=scripts/mixture366
D=docs/verification/issue366/search/catalog
F=$(mktemp -d)
python "$S/check_catalog.py"
python "$S/catalog.py" "$R" "$F/discovery48.jsonl" --seed 366
python "$S/portfolio.py" "$F" "$R" "$B" "$D/incumbent.json"
python "$S/upstream.py" "$UP" "$F/native" --start 10800 --count 3600 --workers 5
python "$S/produce.py" control "$F/control" --seed 36640 --workers 6 --count 576
python "$S/catalog.py" "$F" "$F/fresh48.jsonl" --seed 36640
for p in anchor baseline; do
  python "$S/screen.py" "$F" "$p" "$F/$p.jsonl" --offset 7200
done
python "$S/screen.py" "$F" "$D/incumbent.json" "$F/incumbent.jsonl" --offset 7200
python "$S/compare_catalog.py" "$F" "$D/incumbent.json" "$R/real.json" "$F/catalog"
python "$S/replay_catalog.py" "$F" "$F/catalog"
```

The previous validation bank becomes discovery evidence for this round. The
new anchor, baseline and incumbent use disjoint addresses 10800–11999,
12000–13199 and 13200–14399. All 576 new r0 draws are disjoint by seed.
Frozen plan hashes are linked in [portfolio.json](portfolio.json). The winner
file describes substitutions on top of incumbent.json, which must accompany it.
