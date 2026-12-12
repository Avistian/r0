# Replay the development and reserved comparisons

Start with the [width experiment](../shapes/run.md), including the environment
and input names there. Run in a fresh output directory. Reuse those source
banks, the paired anchor and native ledgers, and the original shape grid.
The scripts refuse to overwrite their output. All generation runs locally.

## Development only

```bash
set -eu
audit_inputs=("$LAB_CACHE" "$CACHE" "$CLS" "$REG" "$ARENA")
for j in $(seq 0 11); do
  python "$S/shape_frontiers.py" "$O" "$W" "$j" "${audit_inputs[@]}"
  python "$S/shape_weights.py" "$O" "$W" "$j"
  python "$S/wide_classes.py" "$O" "$j"
  python "$S/class_audit.py" "$O" "$W" "$j" "${audit_inputs[@]}"
  python "$S/routed_draw.py" "$O" "$j"
  python "$S/routed_grid.py" "$O" "$W" "$j"
done
python "$S/shape_board.py" "$O" "$O/fine-12" 12
python "$S/weight_lock.py" "$O"
python "$S/routed_lock.py" "$O"
wsha=$(sha256sum "$O/weight-lock.json" | cut -d' ' -f1)
rsha=$(sha256sum "$O/route-lock.json" | cut -d' ' -f1)
```

The board holds one line per shape rule feasible on all development
inventories. Read the nine fine coordinates for mean and worst support.
These cover OpenML, BeyondArena, TabArena and local features for both tasks
plus CC18 classification. The fine comparison uses 20 local tables. The
coarse comparison preserves the earlier 17-table results. The difference
between these frontiers therefore includes a change in the local panel.
The passing subset requires both primary coverage and the lower tenth
on every reference. All ties are preserved. Compare the same set of
coordinates across policies. Separate column maxima need not be attainable
together. Neither lock reads the board or the external reports.

## Reserved inventories

Generate the remaining wide and shape supplements as in the width experiment.
Keep the original comparison as a separate result. The following commands
reuse its inputs, with one result directory per policy and inventory.

```bash
for j in $(seq 12 47); do
  python "$S/weight_confirm.py" "$wsha" "$O" "$W" "$j" "${audit_inputs[@]}"
  python "$S/wide_classes.py" "$O" "$j"
  python "$S/class_audit.py" "$O" "$W" "$j" "${audit_inputs[@]}"
  python "$S/routed_draw.py" "$O" "$j"
  python "$S/routed_confirm.py" "$rsha" "$O" "$W" "$j" "${audit_inputs[@]}"
  if [[ "$j" == 14 || "$j" == 47 ]]; then
    for variant in weighted strata routed; do
      python "$S/shape_decision.py" "--$variant" "$O" "$O/$variant-$j.json"
    done
  fi
done
```

The six-reference report uses only inventories 12–14. The full report
uses 12–47 including those first three. Do not treat them as independent
replications. Failed quotas remain unavailable. A missing result cannot
count as a pass. Review the separate proposal and delivery ledgers,
per-family counts, paired class comparison, width support and feature
hits alongside each decision. Keep source generation, context routing,
filtering and diagnostic fitting times separate. The scripts do not
measure training consumption.

## Additional wide classifier comparison

Run after the class schedules above. Keep this exploratory comparison
separate from the original weighted shortlist.

```bash
for j in $(seq 0 11); do
  python "$S/dense.py" "$O" "$W" --block "$j"
done
python "$S/dense.py" "$O" "$W"
dsha=$(sha256sum "$O/dense-lock.json" | cut -d' ' -f1)
for j in $(seq 12 47); do
  python "$S/weight_confirm.py" --dense "$dsha" "$O" "$W" "$j" "${audit_inputs[@]}"
done
python "$S/shape_decision.py" --dense "$O" "$O/dense-47.json"
```

## Disjoint synthetic history

```bash
for j in $(seq 0 11); do
  python "$S/historical_grid.py" "$O" "$W" --block "$j"
  python "$S/historical_confirm.py" pilot "$O" "$W" "$j" "${audit_inputs[@]}"
done
python "$S/historical_grid.py" "$O" "$W"
hsha=$(sha256sum "$O/history-lock.json" | cut -d' ' -f1)
for j in $(seq 12 47); do
  python "$S/historical_confirm.py" "$hsha" "$O" "$W" "$j" "${audit_inputs[@]}"
done
for j in $(seq 0 47); do
  python "$S/history_interactions.py" "$O" "$W" "$j"
done
python "$S/shape_decision.py" --history "$O" "$O/history-47.json"
```

For a development snapshot, pass `--preview N` to historical_grid.py
after completing N inventories. A preview never writes the lock.

## Single inventory with historical ranking

Reuse the route, class and ordinary inventories. The proposed subset
is determined by the schedule before ranking. Each primary delivery
is paired with candidate 6 from its original 2,400-proposal pool.
The controls therefore compare support at fixed delivery count but
different proposal costs.

```bash
for j in $(seq 0 11); do
  python "$S/historical_grid.py" "$O" "$W" --single --block "$j"
done
python "$S/historical_grid.py" "$O" "$W" --single
ssha=$(sha256sum "$O/single-lock.json" | cut -d' ' -f1)
for j in $(seq 12 47); do
  python "$S/historical_confirm.py" --single "$ssha" "$O" "$W" "$j" "${audit_inputs[@]}"
done
python "$S/shape_decision.py" --single "$O" "$O/single-47.json"
```

## Task split sensitivity

```bash
for j in $(seq 0 11); do
  python "$S/historical_grid.py" "$O" "$W" --exposure --block "$j"
done
python "$S/historical_grid.py" "$O" "$W" --exposure
esha=$(sha256sum "$O/exposure-lock.json" | cut -d' ' -f1)
for j in $(seq 12 47); do
  python "$S/historical_confirm.py" --exposure "$esha" "$O" "$W" "$j" "${audit_inputs[@]}"
done
python "$S/shape_decision.py" --exposure "$O" "$O/exposure-47.json"
python "$S/history_report.py" "$O" "$O/history-development" --development
python "$S/history_report.py" "$O" "$O/history-reserved"
```

The two history reports refer to the 2,400-draw history experiment.
Each feature summary counts wins and losses after averaging the two
references within each inventory. Missing interaction results leave
the summary incomplete.

## Balanced widths and locked development replay

```bash
for j in $(seq 0 11); do
  python "$S/stratified.py" "$O" "$j"
  python "$S/historical_grid.py" "$O" "$W" --balanced --block "$j"
  python "$S/historical_confirm.py" --locked-development "$hsha" "$O" "$W" "$j" "${audit_inputs[@]}"
  python "$S/history_interactions.py" --locked-development "$O" "$W" "$j"
done
python "$S/history_report.py" --locked-development "$O" "$O/history-locked-report"
python "$S/historical_grid.py" "$O" "$W" --balanced
bsha=$(sha256sum "$O/balanced-lock.json" | cut -d' ' -f1)
for j in $(seq 12 47); do
  python "$S/stratified.py" "$O" "$j"
  python "$S/historical_confirm.py" --balanced "$bsha" "$O" "$W" "$j" "${audit_inputs[@]}"
done
python "$S/shape_decision.py" --balanced "$O" "$O/balanced-47.json"
```

The main CPU decision requires at least 1,000 deliveries from exactly
1,200 proposals plus actual wide, narrow and feature-dependent masked
deliveries in every inventory. The fixed-delivery screen relaxes only
that volume and shape check to the 1,000-delivery minimum. Even a
successful CPU comparison does not certify training or I2 speed.

### Balanced feature interactions

Run after freezing the policy. For development, replay the frozen
choice with the same audit inputs. For reserved inventories use the
existing balanced confirmation. The interaction probe checks task
identities after reconstructing the routed targets. It samples 128
classification and 64 regression deliveries per inventory using
address priorities and never participates in selection.

```bash
for j in $(seq 0 11); do
  python "$S/historical_confirm.py" --balanced --locked-development "$bsha" \
    "$O" "$W" "$j" "${audit_inputs[@]}"
  python "$S/history_interactions.py" --balanced --locked-development "$O" "$W" "$j"
done
python "$S/history_report.py" --balanced --locked-development "$O" "$O/balanced-locked-report"
for j in $(seq 12 47); do
  python "$S/history_interactions.py" --balanced "$O" "$W" "$j"
done
python "$S/history_report.py" --balanced "$O" "$O/balanced-reserved"
```

A missing primary delivery leaves that inventory unavailable and
blocks the aggregate interaction report. Keep it in the decision.
