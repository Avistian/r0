# Replay numeric and width adjustments

Use [the allocation run](../balance/run.md), including the earlier A, B,
C, D, F and R roots, local data paths and pinned UP archive. U is the
previous allocation directory. Set PYTHONHASHSEED=0, keep the same offline
environment and limit each numerical library to one thread. Use a new W.

```bash
set -eu
S=scripts/mixture366
G=docs/verification/issue366/search/numeric
W=$(mktemp -d)
echo "$W"
python -m unittest discover -s "$S" -p 'check_*.py'
cp "$G/frozen.json" "$W/"
python "$S/numeric_screen.py" "$C" "$B" "$D" "$F" "$A" "$R" "$U" "$W/screen" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/numeric_review.py" "$C" "$B" "$D" "$F" "$A" "$R" "$U" "$W" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
python "$S/upstream.py" "$UP" "$W/native" --start 117408 --count 14400 --workers 7
for pair in 37110 37130; do
  python "$S/numeric_validation.py" "$W" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA" --pair "$pair" --generate
done
python "$S/numeric_validation.py" "$W" "$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA"
```

The first run ranked synthetic coverage and froze the shortlist before
generating new tasks. It recomputed the screen with open-data scores
concurrently with validation. The validation script requires the same
shortlist. Synthetic feature selection sees only accepted candidates,
their context descriptors, response roles and deterministic addresses.
External scores cannot promote a candidate.

## Selection

Use the seven families and Breadth response rules from the
[allocation study](../balance/README.md). Hold proposal addresses and
acceptance fixed within an inventory. Rank accepted classification tasks
by relative medoid coverage. Start ranks at one. Divide each rank by
the numeric multiplier if its context categorical fraction is zero.
Then divide by the middle multiplier at 17–32 active features, or by
the wide multiplier above 32. Take the smallest adjusted ranks within
each quota, breaking ties by address. Restore delivery order by address.
Regression keeps each rule's existing unweighted selection.

The 1,080-setting sweep crosses three allocations and three neighborhood
sizes with eight numeric, five middle and three wide multipliers. The
1,125-setting refinement uses three allocations and three neighborhood
sizes with five values on each multiplier. Three settings overlap.
Use all 18 earlier panels as development. The second grid was informed
by the first. Report the two grids as one exploratory screen.

The packed screen scores primary coverage and the tenth percentile
of 20 matched subsamples. Both must clear 85% for classification and
80% for regression across all panels. Order the passing policies by
the minimum excess above threshold, then minimum probe support.
Use a separate scalar implementation to verify these scores and the
nine open-data metrics for the finalists plus unweighted Margin.
Metadata matches use the original bins, including one bin over 64.
All tested policies use regular widths. These scores cannot resolve
the wider cases identified in the previous study.

## New evidence

The four reference blocks cover 117408 through 131807 inclusive. Each
uses 1,200 anchor, 1,200 baseline and 1,200 mix draws. Neighboring blocks
share one delivery of 1,008 tasks from 2,400 proposals. Evaluate quality
on all 1,600 proposed classifications in each inventory. Use primary and
lower-tenth coverage for each task on each reference. Keep failures even
if a different candidate clears all four references. Treat a passing
result as eligibility for further study. Training and transfer are separate.

## Additional stress tests

```bash
python "$S/numeric_split.py" "$W"
base=$(mktemp -d)
git archive bbb92dd5 src | tar -xf - -C "$base"
PYTHONPATH="$base/src${PYTHONPATH:+:$PYTHONPATH}" python "$S/i2_scope.py" >"$W/cost.jsonl"
```

The transfer stress removes the same four [mechanism cells](../effective/diversity.md)
from each inventory before ranking. Check all 96 held addresses per inventory,
the fit roles, accepted flags, delivery counts and replacements. Exclude these
cells across the entire corpus before using them to measure learner transfer.
The split is a separate sensitivity test. It cannot change the frozen decision.

The historical scope script alternates ordinary execution, two request-local cost
scopes and ordinary execution for each of five previously profiled successful
I2 draws. Check retained identities, recipe and mechanism JSON, labels, splits
and tensors, then verify the cost scope has released its references.
The script times only raw generation. It uses a single Torch thread and
reports wall and process CPU seconds separately. Other CPU work ran
concurrently. Pin the earlier source tree for this comparison. The
[current I2 implementation](../../i2-timing/README.md) already scopes
the reconstructed draw, so both modes would use that scope on current code.

## Reconcile the decision

```bash
python "$S/numeric_handoff.py" "$W"
```

This last pass verifies that all 14,400 confirmation source hashes are
distinct, rebuilds all delivery ledgers, recalculates raw counts and checks
the winner. The replay file pins the external archive, proposal weights,
decision, transfer sensitivity and delivery hashes. The scorecard lists
ordinary and reserved results side by side. The two panels in each inventory
share the selected tasks, so treat this as two delivery replicates.

Run `python "$S/numeric_metrics.py" "$W"` to reconstruct the extended
quality, cost, behavior and structural metrics table from the delivery
records and fresh panel reports.
