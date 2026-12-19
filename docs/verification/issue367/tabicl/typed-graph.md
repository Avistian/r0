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

### What reached the model

The [loader audit](graph-fresh.json) found a valid draw for every slot.
It took 1,248 proposals to fill all 384 slots. The most frequent
rejections were incomplete class support (485), low predictability
(154) and nonfinite graph values (128). The training loader recovered
1,536 disjoint views with 393,216 query targets.

| Target | Tables | Tables with categorical features | Training views |
|---|---:|---:|---:|
| Binary | 128 | 96 | 512 |
| Multiclass | 128 | 96 | 512 |
| Regression | 128 | 96 | 512 |

Across the tables, 3,532 of 10,293 features (34.3%) were categorical.
Of these, 42 had more than 32 observed levels, 12 had more than 128
and five had more than 256. The minority class made up less than 20%
of the labeled rows in 140 binary views and less than 10% in 74.

The [proposal counts](graph-profile-fresh.json) explain why a fixed
number of raw draws would give a different training mix. Of 128 slots
per task, 70 regression, 43 binary and 18 multiclass slots succeeded on
the first proposal. Filling them took 223, 357 and 668 proposals
respectively. Each retry kept the requested task and feature types.

The [same audit](graph_profile.py) counts columns that disappeared
when the generator produced a constant in the context. Of the 96
requests for a category with a ceiling above 32, 11 disappeared,
43 had at most 32 observed levels and 42 exceeded 32. Only five of
the 22 requests for a ceiling of 320 yielded more than 256 levels.

The [permutation check](graph-signal-fresh.json) found that shuffling
categorical columns reduced tree skill by more than .01 on 193 of 288
tables with categories. The median drop was .0555. On the 41 tables
with a column exceeding 32 levels in the 2,304 fitting rows, shuffling
only those columns gave a median drop of .0009. Eleven of those drops
exceeded .01.

### Does the information survive preprocessing?

The [input audit](check_graph_values.py) reconstructs category frequencies
from the 768 context tokens in each column. It checks every packed code
and the standardized value that enters the model. The [counts](graph-values-fresh.json)
cover all 1,536 views. They agree with the separate packing check below.

- Of 3,616,768 categorical query cells, 9,270 (0.26%) had a context
  level outside the 32 retained ones. Another 1,941 (0.05%) were new.
  The model receives zero for both groups.
- Each source has four views. Of 14,128 categorical columns counted
  over these views, 152 had a single level in that view's support.
  Their packed values had zero range. A feature that varies on the
  full table can still be constant in an individual window.
- Every classification support included all declared classes. Eight
  binary query windows had a single class. Ten regression queries were
  more than ten context standard deviations from the mean. Every
  normalized target was finite.

These are checks of already accepted examples. No query outcome edits
the selection or training schedule.

### Can a query repeat an entire labeled feature vector?

Yes. The [row audit](check_graph_values.py) checks exact equality
within each 768 + 256 view, both before encoding and at the scalar
inputs to the transformer. Row IDs are disjoint. Two different rows
may still have the same values. A query counts once no matter how many
support rows match. In the last column, every matching labeled example
must agree on the target and that target must equal the query target.

| Target | Queries | Raw input matches | After encoding | Exact unanimous answers on raw inputs |
|---|---:|---:|---:|---:|
| Binary | 131,072 | 10,964 | 11,045 | 9,651 |
| Multiclass | 131,072 | 10,052 | 10,154 | 5,617 |
| Regression | 131,072 | 24,397 | 24,690 | 18,679 |
| All | 393,216 | 45,413 | 45,889 | 33,947 |

Encoding created 476 additional matches. In 10,849 of the original
matches, the labeled rows disagreed on the target. An exact match
therefore need not determine the answer. No model predictions are
used here. See the [context diversity check](graph-diversity.md)
for the separate follow-up draw.

The [packing check](graph_packing.py) takes the exact input values
produced by the transformer before feature grouping. It fits one
depth-limited tree per view using the 768 context rows, then scores the
256 synthetic queries. No table is selected using these results.
The [scores](graph-packing.json) below cover the 288 tables with
categorical features. The last column gives the mean loss of skill
after shuffling the categorical columns jointly across query rows.

| Encoding | Mean skill | Drop after shuffling |
|---|---:|---:|
| Original integer codes treated as numbers | .36210 | .23485 |
| Ordinary context ranks, cap 32 | .35587 | .21138 |
| Context ranks, retain all levels | .35618 | .21223 |

Keeping all levels gained .00031 [−.00070, .00194] over ordinary
ranks. Using original codes gained .00623 [.00020, .01378]. These
paired 95% intervals resample physical tables 10,000 times and keep
their four views together. On the 39 tables with at least one affected
view, the corresponding gains were .00205 [−.00552, .01393] and
.03515 [−.00281, .08407]. The fit on an integer encoding can exploit
the order assigned by the graph. That order may have no counterpart
in a real nominal variable. A tree can recover useful signal from the
ranked features, but this test alone says little about what attention
will learn.

### What did the small transformer learn in 384 updates?

[All four runs](graph-fresh-study.json) reproduced their initial and
final scores on the 96 synthetic validation examples. Within each seed
the initial weights and training order matched. The trained weights
differed by input policy. Skill zero denotes the constant predictor.

| Seed | Encoding | Step 0 | Step 192 | Step 384 | Binary at 384 | Multiclass at 384 | Regression at 384 |
|---|---|---:|---:|---:|---:|---:|---:|
| A | Declared categories | −.04280 | −.00696 | .00159 | .01571 | −.01955 | .00861 |
| A | Numerical codes | −.04280 | −.00816 | .00143 | .01685 | −.02115 | .00860 |
| B | Declared categories | −.03668 | −.01638 | −.00938 | −.00465 | −.02854 | .00505 |
| B | Numerical codes | −.03668 | −.01551 | −.00904 | −.00248 | −.02725 | .00262 |

Both encodings gained from initialization. The final score difference
for declared categories minus numerical codes was +.00015 on A and
−.00034 on B. Both policies still trailed the constant on multiclass
tasks. This short run verifies training on the new examples and shows
little separation between the two input encodings. It does not show
that the new prior transfers better than S1. The [longer experiment](graph-training.md)
uses declared types, two training seeds and 10,000 updates.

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
python "$doc/graph_profile.py" --root "$OUT" --pilot \
  --out "$OUT/graph-profile-fresh.json"
python "$doc/check_graph_values.py" --root "$OUT/graph-fresh" \
  --out "$OUT/graph-values-fresh.json"
python "$doc/graph_packing.py" --root "$OUT/graph-fresh" \
  --audit "$OUT/graph-fresh.json" --out "$OUT/graph-packing.json"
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
