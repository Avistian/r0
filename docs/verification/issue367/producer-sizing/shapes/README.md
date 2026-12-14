# Which substitutions can the existing S1 schedules support?

The primary pilot compares the full, unchanged schedules. Each has 10,000
tables and 10,240,000 query targets. The table below counts how many slots
in the native prefix could pair with a different arm at each retained
checkpoint if matching could reorder the prefix. It does not reorder
training or identify the transfer effect of a mechanism.

For each arm we verified all payload hashes, linked the schedule to its
published ledger and counted distinct context targets for classification.
The pairing key contains task head, declared class count, active width and
shape label. Every table has 4,096 rows including 3,072 context rows. The
stricter diagnostic also matches the number of labels seen in context.
Regression uses zero for this field. Neither key uses query labels.

The maximum number of pairs is the sum of the smaller count in each
matching bin. Substitution excludes reused identities, source and payload
hashes. These exclusions cost no additional matches against native in S1.
A donor slot can only be used once. The single-family ceilings in the
linked files draw from the same reference slots and cannot be summed.
Feature cells include both context and query rows. Positive percentages
mean a larger arm than native. Cell count alone cannot predict runtime.

| Arm | Update | Tables | Shape matches | Also match observed labels | Regression vs native | Feature cells vs native |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [history](history.json) | 625 | 2,500 | 2,188 | 2,021 | -80 | +23.955% |
| [history](history.json) | 1250 | 5,000 | 4,350 | 4,117 | -123 | +30.209% |
| [history](history.json) | 1875 | 7,500 | 6,600 | 6,321 | -188 | +28.152% |
| [history](history.json) | 2500 | 10,000 | 8,769 | 8,476 | -248 | +30.497% |
| [revised-split](revised-split.json) | 625 | 2,500 | 2,313 | 2,139 | -49 | -0.536% |
| [revised-split](revised-split.json) | 1250 | 5,000 | 4,705 | 4,420 | -41 | +0.059% |
| [revised-split](revised-split.json) | 1875 | 7,500 | 7,139 | 6,771 | -45 | -0.296% |
| [revised-split](revised-split.json) | 2500 | 10,000 | 9,554 | 9,137 | -69 | +0.019% |
| [nine-wide](nine-wide.json) | 625 | 2,500 | 2,311 | 2,137 | -42 | -0.280% |
| [nine-wide](nine-wide.json) | 1250 | 5,000 | 4,699 | 4,414 | -32 | +0.421% |
| [nine-wide](nine-wide.json) | 1875 | 7,500 | 7,140 | 6,769 | -42 | +0.013% |
| [nine-wide](nine-wide.json) | 2500 | 10,000 | 9,550 | 9,133 | -69 | +0.192% |
| [equal-weight](equal-weight.json) | 625 | 2,500 | 862 | 820 | +134 | -0.962% |
| [equal-weight](equal-weight.json) | 1250 | 5,000 | 1,685 | 1,623 | +306 | -1.521% |
| [equal-weight](equal-weight.json) | 1875 | 7,500 | 2,508 | 2,441 | +465 | -1.342% |
| [equal-weight](equal-weight.json) | 2500 | 10,000 | 3,331 | 3,232 | +608 | -1.726% |

## How to interpret E2 feasibility

The native reference is entirely graph-augmented. At a hypothetical 10%
single-family substitution (1,000 slots), a family needs at least 1,000
eligible matches. A mathematical match alone cannot isolate topology,
noise, readout or a sampling law. The records do not establish that the
remaining factors were held fixed. A task-shape intervention deliberately
changes shape and needs its own matching rule. Preserve shortages and
require a separately reviewed factor specification and challenge split.

With observed label counts matched, History soft-routing can fill up to
1,455 slots. It is the only non-graph-augmented family in any individual
donor arm with enough matches for this example. The largest equal-weight
family ceiling is 154 slots (fitted-tree/dt). History also has 30.497% more
feature cells overall than native, so equal query targets alone do not
establish comparable compute.

The 10% example is a sensitivity check. No intervention mass, exposure,
candidate or budget changes here. This report has no measured learner
outcomes, equal-cost comparison or GPU authorization.

## Replay

From the repository root set ROOT to the directory holding all five local
arm directories described in [the packing report](../final/README.md).
The output directory must be new.

```bash
OUT=$(mktemp -d)
PYTHONPATH=src:scripts python -m mixture367.shape_support "$ROOT" --out "$OUT/shapes"
for file in "$OUT"/shapes/*.json; do
    cmp "$file" "docs/verification/issue367/producer-sizing/shapes/$(basename "$file")" || exit 1
done
```

The [reader](../../../../../scripts/mixture367/shape_support.py) checks
the committed S1 publications. It refuses a changed ledger, schedule or
payload. Only aggregate counts and differences are published.
