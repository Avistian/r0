# How many distinct tables do these experiments cover?

**The frozen draw has 40,000 distinct training views from 10,000 sources.**
Both seeds and all layouts deliberately use the same views. After
six complete runs there are 240,000 presentations to learners and
still 40,000 distinct views. The 96 monitor tables are separate.

A table is a particular set of observed rows. A graph fit is the
mechanism that generated rows. Different observations can come
from the same fit. Two different fits can also implement the same
relationship. Neither a new seed nor a new table proves a new
underlying function.

## What we actually checked

The [input audit](../../../scripts/architecture35/distinct.py) reads
the exact 32-bit floating-point inputs seen by the learner. It verifies
the digests, byte offsets and schedule permutations. For each view it
canonicalizes signed zero and sorts rows within the context and query
splits separately. Reordering those rows leaves the fingerprint
unchanged. Moving a row across the split or changing a feature can
change it. The comparison retains column order. No source ID, seed,
slot or packet number enters the content fingerprint.

Run the following after [preparing the private cache](longer-replay.md#check-input-separation).

```bash
python -m architecture35.distinct "$LAB/prepared"
```

| Fingerprint | Unique training views | Extra copies | Unique monitors | Cross-set matches |
|---|---:|---:|---:|---:|
| Features and targets, including class count | 40,000 | 0 | 96 | 0 |
| Features alone, ignoring task type | 40,000 | 0 | 96 | 0 |

The [aggregate counts](medium/distinct.json) are reproducible without
publishing rows or individual fingerprints. The [tests](../../../tests/model/test_long35.py)
include a permuted duplicate, a label change, a context/query swap
and overlap with a monitor. This is a check for exact duplication in
the model representation. It cannot detect all feature permutations,
small perturbations or equivalent data-generating functions.

I then [removed the column-order assumption](overlap.md) and found
the same 40,000 distinct views. Within those tables, 1.76% of query
vectors matched at least one labeled row. This is a separate risk
from whole-table duplication. Longer training improved Skill on all
three layouts after excluding such queries on the development panel.

## How that differs from a 50M campaign

The [three-stage schedule](../graph-supply/screen-inventory.csv)
would train on 49,057,200 tables in stage A, 822,400 in B and 120,400
in C. B and C draw fresh graphs in this plan. A reserves 13 of every
200 positions for Equal-weight. Only eligible typed binary slots can
draw again from an existing graph. A fit supplies at most four draws,
including the first. Each draw must pass its own checks. A refusal
ends reuse of that fit.

The [120,000-table generation trial](../graph-supply/screen-supply.md)
measured 91,057 delivered graph fits, 21,143 additional disjoint draws
and 7,800 Equal-weight deliveries in A. It recorded identities and
batch digests. It did not establish content uniqueness for all
120,000 individual tables. Applying the measured rates to A gives
the following projection.

| Quantity | Calculation | Tables |
|---|---|---:|
| Equal-weight | 49,057,200 × 13 / 200 | 3,188,718 |
| Later draws from a fit | round(49,057,200 × 21,143 / 120,000) | 8,643,470 |
| First draws from delivered graph fits | 50,000,000 minus both rows above | 38,167,812 |
| Total training positions | All three stages | 50,000,000 |

Only the quota and schedule totals are fixed. The two graph counts
depend on rejection and reuse. This uses the newer screened trial,
which supersedes the reuse estimate in the earlier inventory.

I checked all 1,671 planned windows. The [address allocator](../../../scripts/graph_supply/campaign.py)
starts at 2,147,483,648, assigns 42 addresses per position at window
level and ends at 4,247,483,648 exclusive. This leaves 47,483,648
addresses below the 32-bit limit. The windows are contiguous and
disjoint. Each slot has a 16-attempt starting page. Further attempts
require recorded grants from a common pool inside that window.
Exhaustion stops generation. This check covers the schedule and
address bounds. The 50M campaign has not been run.

### Replay the count and window checks

Use the [replay environment](longer-replay.md#verify-the-published-result-offline).
This only reads the published inventory and trial counts. Each
window check exercises the edges of the initial pages and the
first grant from the overflow pool. It never generates a table.

```bash
python - <<'PY'
import csv
from collections import Counter
from pathlib import Path
from graph_supply import campaign, curriculum

base = Path("docs/verification/graph-supply")
def rows(name):
    with (base / name).open() as stream:
        return list(csv.DictReader(stream))

trial = rows("long-screen-cpu-supply.csv")
inventory = rows("screen-inventory.csv")
sizes = tuple(int(r["tables"]) for r in inventory)
layout = curriculum.Layout(sizes, 3670001)
counts = Counter()
cursor = 0
for window in layout.windows():
    begin, end = campaign.start(window.first), campaign.start(window.end)
    assert window.first == cursor and window.count > 0
    assert campaign.address(begin, window.count, 0, 0, None) == begin
    last = campaign.address(begin, window.count, window.count - 1, 15, None)
    ledger = campaign.Ledger(begin, window.count, lambda row: None)
    extra = campaign.address(begin, window.count, 0, 16, ledger.grant)
    assert begin < last < extra < end <= 2**32
    counts[window.stage] += 1
    cursor = window.end
assert counts == {r["stage"]: int(r["windows"]) for r in inventory}
assert cursor == 50_000_000
print(counts, cursor, campaign.start(cursor))

def total(key):
    return sum(int(r[key]) for r in trial)

assert total("distinct_graphs") + total("reused") + total("equal") == total("tables")
assert all(int(r["max_uses"]) <= 4 for r in trial)
later = round(sizes[0] * total("reused") / total("tables"))
equal = sizes[0] * 13 // 200
print(cursor - later - equal, later, equal)
PY
```

## Acceptance check for production

1. Track attempted proposals, refusals, fit identities, draw numbers
   and consumed slots across every worker, stage and restart. Exclude
   warmup, replay, discarded successes and failed or skipped updates.
2. Keep a second, content-only index across the whole campaign.
   The [existing batch digest](../../../scripts/graph_supply/input_replay.py)
   also includes identity, which is useful for replay. A content key
   must omit it to find a repeated table under a new ID. Fifty million
   32-byte digests occupy 1.6 GB before slot metadata and index overhead.
   Sorting within each large table adds work. Measure this overhead
   and learner wait before making the check part of the production path.
3. Record duplicate rates by generator, shape and task. Separate a
   retry of the same committed slot from a second slot containing the
   same input. Flag exact duplicates before granting new-table credit.
   Replacing a duplicate changes the sampling law, so report the
   affected strata and recheck the mixture.
4. Sample pairs with similar feature statistics and compare their
   conditional predictions on shared probes. Repeated relationships
   may teach less even when no two tables are identical. Keep that
   evidence separate from exact counts.

The distinction matters for budgeting. A requirement for 50M unique
functions would need a different design and a new cost estimate.
