# Generating new binary tasks and categorical features

The [input audit](task-mix.md) found too few distinct binary sources for
a third of a 10,000-table run. The [replay](origins.md) found many
unmarked categorical features and none with more than 16 observed levels
in the checked training draws. Recoding existing columns or grouping
class labels [had mixed effects](task-results.md). This experiment creates
new graph nodes and new targets. The existing S1 publication and the
[three source comparisons](screen-plan.md) stay unchanged.
The [10,000-table plan](graph-training.md) keeps the larger draw
separate from the two small trials below.

## Request the types before generating the data

The [sampler](typed_graph.py) uses the already pinned graph prior offline.
A block of 48 slots crosses three tasks, four requested widths (8, 16, 32,
64) and four requested fractions of categorical features (0, ¼, ½, ¾).
Binary targets have two classes at the graph node. In eight blocks,
each multiclass count from three through ten has 16 slots. A failed
proposal gets a different graph seed with the same requested types.

Most categorical nodes have 2–9 possible values. The last two fractions
request one node with 10–32 values. The last fraction also requests one
with 64, 128, 192 or 320 possible values. These numbers are ceilings.
The prior can produce a constant, an imbalanced feature or a smaller
observed vocabulary. Count the levels actually available to the model.

- Reject nonfinite cells or invalid observations. Drop features constant
  in the 3,072 labeled rows in original column order and retain the node
  types of the remaining columns. Require at least one surviving category
  in each slot that requests categories.
- Check class support, target variation and aliases on the context.
  Require the four disjoint 768-row supports to pass the training screen.
  The existing predictability filter uses out-of-bag predictions on the
  context. The query labels can affect integrity checks and content hashes.
  They do not determine the requested types, column selection, training
  order, partition membership or predictability score.
- [Verify each payload](audit_typed_graph.py) through the training loader.
  Reconstruct its identity, typed integer codes and declared vocabulary.
  Check disjoint coverage of the original 4,096 row IDs and their labels,
  the accepted and rejected proposal sequence and all file digests.
- [Measure predictive information](graph_signal.py) separately. Fit a
  single depth-limited tree on three of the labeled partitions, then
  score the fourth. Jointly permute the categorical columns eight times,
  holding the remaining features fixed. Repeat for numeric columns and
  for categories with more than 32 levels in the fitting rows. Report
  the drop in relative skill. These are diagnostics conditional on prior
  acceptance using all 3,072 labeled rows. They neither select training
  examples nor establish that a neural learner will use a feature.

## One proposal per slot

The [48-slot check](graph-probe3.json) accepted 19 tables, including seven
binary, three multiclass and nine regression. It rejected four nonfinite
graphs before writing a training file. All 76 training views were
verified. A separate process regenerated all 48 proposals. Its selection
log and all 19 accepted files were byte-identical.
The 19 tables have 151 categorical columns among 535 features.
Thirteen tables have a categorical feature. Only one column has more
than 32 observed levels.

The [permutation check](graph-signal-probe3.json) found a drop greater
than 0.01 on nine of those 13 tables. The median drop was 0.1731. For the
single column above 32 levels it was −0.0001. The sample is too small to
infer the prevalence of useful large vocabularies.

## Paired training check

Use eight new blocks starting at slot 48. Cap each slot at 48 proposals
and report any exhausted slots. The [small-model trainer](learn_typed_graph.py)
uses fresh local parameters and two policies on the same accepted graphs.
One preserves declared categories through the ordinary rank encoder.
The other recovers the original integer category codes and exposes them
as numbers. Both retain identical feature counts, row IDs, training order,
targets, optimizer, batch size and initialization within each seed.

Each source supplies four disjoint views of 768 context and 256 query
rows. One pass over those views at batch four gives as many updates as
there are accepted sources. Evaluate at step zero, halfway and the final
step on the same 96 balanced S1 validation tables as the larger runs.
[Replay](typed_graph_study.py) initialization and exported weights and
recompute all 12 validation cells. Only the intermediate point comes
directly from the training log. Compare seeds separately. The short CPU
test checks the data path and early learning. It cannot pick the best
mixture for the paper-size model.

## Reproduce locally

Use `SRC`, `VCPU` and the single-thread environment in [the source
replay](origins.md), plus the existing S1 and control paths in
[the window study](replay-windows.md). Keep generated episodes,
unrounded results and trained weights outside version control.
Run from the repository root with fresh output paths.

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture367"
doc=docs/verification/issue367/tabicl
generate_trial() {
  local name="$1" start="$2" stop="$3" attempts="$4"
  env -u PYTHONPATH PYTHONHASHSEED=0 HF_HUB_OFFLINE=1 "$VCPU" -s -P -B \
    "$doc/typed_graph.py" --upstream "$SRC" --start "$start" --stop "$stop" \
    --attempts "$attempts" --out "$OUT/graph-$name"
  python "$doc/audit_typed_graph.py" --root "$OUT/graph-$name" \
    --out "$OUT/graph-$name.json"
  python "$doc/graph_signal.py" --root "$OUT/graph-$name" \
    --audit "$OUT/graph-$name.json" --out "$OUT/graph-signal-$name.json"
}
generate_trial probe3 0 48 1
generate_trial repeat 0 48 1
diff -qr "$OUT/graph-probe3" "$OUT/graph-repeat"
generate_trial fresh 48 432 48
for letter in a b
do
  control="$(dirname "$OUT")/paper-v2-10000-$letter"
  if test -d "$control/interrupted"
  then
    control="$control/interrupted"
  fi
  for policy in typed codes
  do
    python -u "$doc/learn_typed_graph.py" --pool "$S1" \
      --root "$OUT/graph-fresh" --audit-file "$OUT/graph-fresh.json" \
      --control "$control" --letter "$letter" --policy "$policy" \
      --out "$OUT/graph-fresh-$letter-$policy"
  done
done
python -u "$doc/typed_graph_study.py" --pool "$S1" --root "$OUT" \
  --out "$OUT/graph-fresh-study.json"
```
