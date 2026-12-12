# Search design and reproduction

Freeze the seven-family base and replace 6, 12, 18 or 24 percent of all
proposals. Each of the 48 original families can take 1% or 2%, using original
or argmax targets. Modes can coincide for regression and direct labels.
A nominal combination does not guarantee distinct data or an accepted draw.

1. Reuse the earlier synthetic discovery and validation panels as discovery
   only. Draw 4,096 recipes at each replacement mass. The weighted track
   estimates gains from family-level feature and probe hits, with rejection,
   cost and weakness penalties. A second percent changes the cost and quality
   estimates, but cannot add bits to this first proxy.
2. Run four parallel searches to fill every missing pair of distinct families
   with all mode and weight settings at each mass. Fill every feasible
   (number of families, number with source targets) cell. Cover residual
   three-family settings at 24%. The [proposal recount](design.json)
   found 18,048/18,048 pairs per mass, 484/484 cells and 1,106,944/1,106,944
   triples pooled across masses. Seven initial duplicates and 4,645 additions
   give 21,022 distinct proposals. This does not cover every triple at each
   mass or all higher-order interactions.
3. In the balanced track, score these proposals in four processes. Use exact
   masks for each 12-address block and the remaining base after displacement.
   Count feature and four-probe hits on accepted discovery anchors with
   third-neighbour radii. Prefer smaller shortfalls against 720 classification
   passes and at most 24 weak plus failed draws. Then maximize summed hits
   minus weak counts, twice failures and 0.05 times worker seconds. Only 8 of
   6,922 recipes at 24% had zero proxy shortfall versus 5,183/5,696 at 6%.
   These are screening counts with unequal support.
4. Freeze [two picks per mass](shortlist.json). Use fresh native addresses
   14400–15599 for the anchor, 15600–16799 for native and 16800–17999 for
   the base. Pair both target modes on the same 1,152 control draws from
   seed 36650. Replace non-core positions in a fixed permutation within
   each of 12 task/width strata. Preserve failed positions without redrawing.
   Compare both prior leaders and all eight finalists. Use the existing
   worst-margin rule in leaderboard.py, independent of real hits.
5. Freeze the winner before the repeat. Use native addresses 18000–21599
   and only the 120 union addresses required by the two substitution plans
   from control seed 36660. The repeat audits stability without reranking.

## Offline commands

Follow [the setup](../../run.md) and [catalogue reproduction](../catalog/README.md)
through discovery. R, B, F and UP have the meanings used there. Use an existing
upstream-compatible environment for upstream.py. HASHSEED and single-thread
settings apply to every process. Retain the output paths and raw banks locally.
Timing-dependent proposals can change when re-running discovery. To reproduce
the selected validation panel, use the committed plan files and the original
proposal logs with matching hashes.

```bash
S=scripts/mixture366
D=docs/verification/issue366/search
W=$(mktemp -d)
T=$(mktemp -d)
python "$S/check_weights.py"
python "$S/weights.py" "$R/control.jsonl" "$F/discovery48.jsonl" "$B" "$W/search"
python "$S/expand.py" "$W/search"
python "$S/shortlist.py" "$R/control.jsonl" "$F/discovery48.jsonl" "$B" "$W/search"
for root in "$W" "$T"; do
  offset=10800
  if [ "$root" = "$T" ]; then offset=14400; fi
  python "$S/upstream.py" "$UP" "$root/native" --start $((offset+3600)) --workers 6
  for p in anchor baseline; do
    python "$S/screen.py" "$root" "$p" "$root/$p.jsonl" --offset "$offset"
  done
  python "$S/screen.py" "$root" "$D/catalog/incumbent.json" "$root/incumbent.jsonl" --offset "$offset"
done
python "$S/produce.py" control "$W/control" --count 1152 --seed 36650 --workers 4
for m in argmax source; do
  python "$S/catalog.py" "$W" "$W/$m.jsonl" --mode "$m" --seed 36650
done
python "$S/validate_weights.py" "$W" "$D/catalog" "$R/real.json" "$W/weighted"
python "$S/replicate.py" "$T" "$W/weighted"
python "$S/replicate.py" "$T" "$W/weighted" --real "$R/real.json" > "$T/replication.json"
python "$S/open_profiles.py" "$W" "$W/weighted" "$CLS" "$REG" "$ARENA" > "$W/open.json"
python "$S/extra_real.py" "$W" "$LAB_CACHE" "$CACHE"
python "$S/short_context.py" "$W" > "$W/context.json"
```

## Public metadata and local tables

Use the cached cls_datasets.csv and reg_datasets.csv from the
[TabDPT training split inventory](https://github.com/layer6ai-labs/TabDPT-training/tree/af0340c5cdebe2ceb6b94c09d6f9564ee80b89df/data_splits)
as CLS and REG. Count each OpenML ID once, without assuming independent
origins. Use reported features minus the target and total missing values
over the reported table including target. Two class counts are unknown.
ARENA is the local [BeyondArena metadata](https://github.com/autogluon/tabarena/blob/1ce4cae6c12972227dea6247bac83234a2915748/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv).
Its 3,722 split rows collapse to 142 names after checking consistent dimensions,
class count, task and missing fraction. This does not establish TabArena
row-level qualification. Input fingerprints are in open.json.

Use width cutoffs 4, 8, 16, 32, 64 and missing fraction cutoffs 0, .01, .05,
.20, inclusive upper bounds plus overflow bins. Compare to observed synthetic
context widths and missingness. Use seeds 366–465, matched accepted counts
per task, and equal dataset weights. Total variation is half the sum of
absolute bin-frequency differences. LAB_CACHE supplies the additional
l051 OpenML, l052 numeric and l055 TabReD feature arrays described in
[the separate audit](extra_real.md). No row data is included in this repository.
