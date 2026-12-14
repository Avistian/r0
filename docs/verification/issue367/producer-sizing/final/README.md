# Five offline S1 schedules at 4,096 rows

All five schedules passed local CPU packing. Each exposes 10,000 tables in
2,500 batches of four. Each table contains 3,072 context rows and 1,024 query
rows. This matches the primary budget of 10,240,000 query targets per arm.
No model was trained by this check. GPU throughput, evaluation, live reader
stalls and dollar costs are **NOT MEASURED**.

## What reached the reader

Each arm keeps its complete proposal budget, including quality and generator
refusals. Unselected means accepted but outside the recipe's selection.
Surplus means selected but outside the fixed exposure. The linked reports
include per-family accepted, refused and packed counts. A zero count can be
absent from a histogram.

| Arm | Blocks | Draws | Refused | Accepted | Unselected | Surplus | Packed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [native](native.json) | 14 | 16800 | 3126 | 13674 | 0 | 3674 | 10000 |
| [history](history.json) | 10 | 24000 | 488 | 23512 | 13432 | 80 | 10000 |
| [revised-split](revised-split.json) | 10 | 12000 | 14 | 11986 | 1906 | 80 | 10000 |
| [nine-wide](nine-wide.json) | 10 | 12000 | 14 | 11986 | 1906 | 80 | 10000 |
| [equal-weight](equal-weight.json) | 20 | 23040 | 7961 | 15079 | 0 | 5079 | 10000 |

## Shape differences

The number of targets matches across arms. Compute per table varies with
width and head. We count distinct context labels for classification because
the declared output vocabulary can include classes absent from the sample.
These counts describe context diversity. They do not change the recorded
task head or the evaluation slices. No query labels take part in this count.

| Arm | Regression | 1 label | 2 labels | 3+ labels | Families | Mean width | Max width | Above 64 | Above 256 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 3581 | 0 | 948 | 5471 | 1 | 29.4 | 64 | 0 | 0 |
| history | 3333 | 0 | 1116 | 5551 | 7 | 38.36 | 512 | 480 | 150 |
| revised-split | 3512 | 0 | 913 | 5575 | 7 | 29.4 | 96 | 90 | 0 |
| nine-wide | 3512 | 0 | 916 | 5572 | 7 | 29.45 | 96 | 90 | 0 |
| equal-weight | 4189 | 0 | 627 | 5184 | 47 | 28.89 | 64 | 0 | 0 |

## Measured CPU work

Preparation sums elapsed block times, including rejected and surplus work.
It is a worker-hour estimate on a shared machine. Parallel jobs overlap.
Assembly is serial. Ready GiB is the published schedule footprint and
excludes rejected candidates, scratch and extra copies for transport.
The last two columns measure the local packing trace from the start of
its first batch through the end of its last batch. They include no
learner compute or host-to-device transfer.

| Receipt | Worker h | Slowest block s | Assembly s | Ready GiB | Audit s | Audit tables/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [native](native-published.json) | 5.27 | 1581 | 120.1 | 10.87 | 252.7 | 39.58 |
| [history](history-published.json) | 9.71 | 3887 | 104.7 | 13.94 | 307.1 | 32.56 |
| [revised-split](revised-split-published.json) | 4.37 | 1834 | 82.4 | 10.86 | 215.0 | 46.52 |
| [nine-wide](nine-wide-published.json) | 4.36 | 1796 | 102.2 | 10.88 | 292.6 | 34.18 |
| [equal-weight](equal-weight-published.json) | 14.33 | 2944 | 91.5 | 10.73 | 172.1 | 58.12 |

## How many producers could build the next pool in time?

For the planned pilot, **prepare all 10,000 before training**. Online
generation needs zero workers during that run. The ready-file reader has
two workers. Verify its wait fraction on the operator's host.

For a hypothetical sequence of pools, each cell shows single-thread
workers needed with no spare time / with 20% of the deadline reserved.
Each worker takes the next whole inventory in plan order. We replay the
measured durations unchanged and add the measured serial assembly time.
A dash means even one worker per inventory cannot meet that deadline.
The ceiling is the fastest rate under this model. More workers cannot
split an individual inventory. Real scaling, storage contention and CPU
reservations require measurement. A 3 tables/s column is a planning
scenario, not an observed A100 rate.

| Arm | 1 table/s | 2 tables/s | 3 tables/s | 4 tables/s | 5 tables/s | Ceiling tables/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native | 2 / 3 | 5 / 7 | 7 / 14 | 14 / 14 | 14 / — | 5.88 |
| history | 5 / 5 | 10 / 10 | — / — | — / — | — / — | 2.51 |
| revised-split | 2 / 3 | 4 / 5 | 7 / 10 | 10 / 10 | 10 / — | 5.22 |
| nine-wide | 2 / 3 | 4 / 5 | 8 / 10 | 10 / 10 | 10 / — | 5.27 |
| equal-weight | 7 / 8 | 18 / 20 | 20 / — | — / — | — / — | 3.29 |

## Reconciliation

Verify the published records with `sha256sum -c SHA256SUMS` here. For an
independent local rerun from the repo root, set ARM to a row name above,
ROOT to that arm's retained local directory and OUT to a fresh file.

```bash
D=docs/verification/issue367/producer-sizing/final
PIN=$(sha256sum "$D/$ARM-published.json" | cut -d' ' -f1)
PYTHONPATH=src:scripts python -m mixture367.verify_supply "$ROOT" \
    --sha256 "$PIN" --tables-s 3 --out "$OUT"
cmp "$OUT" "$D/$ARM.json"
```

ROOT contains pool/published.json, pool/selection.jsonl, pool/ready/
(schedule and episodes), audit/result.json and audit/audit/events.jsonl.
The verifier checks each episode digest, scheduled slot, width, delivery,
batch and acknowledgement. Retain the local files separately. The public
records provide digests and summaries without the full payloads or traces.
For another demand, rerun with the observed tables/s and omit the final cmp.

## Selection caveats

[The original S1 plan](plan.json) covers 64 blocks and 87,840 proposals.
Each block receipt digest matched the corresponding publication. Of the
50,000 packed tables, only History uses widths above 256. Equal-weight
means 480 proposals for each of 48 families. All 480 analytic/gp requests
were refused because the exact GP reference is limited to 1,024 rows.
The resulting pool contains 47 families with unequal frequencies. No
refusal was replaced. Interpret any comparison as a test of this draw
policy with its observed acceptance, not uniform exposure.

The source hashes in the selected ledgers show correlated inputs.
Revised split and Nine-wide share 9,879 of 10,000 source hashes.
History shares 4,377 with Revised split and 4,385 with Nine-wide.
All other pairs share zero recorded hashes. Native uses a single family
label for the upstream stream. A hash intersection counts common source
arrays under each preparation path. It does not imply identical transforms,
slot order or independent mechanisms.

For the 9,879 common sources between Revised split and Nine-wide, a
second check compared the packed values and tags byte for byte via SHA-256,
plus decoded feature schemas, context counts, context and query targets,
classes, string dictionaries and task types. All 9,879 matched. Of those,
6,515 occur at different slots. The remaining 121 source selections per
arm differ. Preserve both arms as agreed. A measured gap between them
could reflect training order as well as which tables changed.
