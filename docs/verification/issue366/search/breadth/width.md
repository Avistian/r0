# Exploratory width allocation

The [66 passing frontier entries](width-passing.csv) are separate from the
frozen leaderboard. The production mixture has a 64-predictor ceiling.
This offline extension uses the lower-level observation routine with an
explicit research identity. All width results are development diagnostics.
No learner was trained.

| Best passing example by objective | Narrow / wide deliveries | Worst synthetic % | OpenML 394 / 103 | TabArena 38 / 13 | Rows 14 / 3 |
|---|---:|---:|---:|---:|---:|
| TabArena | 0 / 90 | 86.46 / 86.82 | 280 / 92 | 35.43 / 13 | 9.07 / 0.87 |
| OpenML total | 24 / 30 | 86.28 / 88.00 | 320 / 97 | 28.99 / 13 | 9.16 / 0.94 |

Each delivers 1,008 from 2,400 attempts. The wide allocation makes
a difference on coarse metadata. The top bin groups all widths over 64.
A 96-column table can match a 1,776-predictor dataset in that bin.
No claim of equivalent dimensionality, data distribution or predictive
quality follows. External scores were used to identify these examples.
Keep them out of the frozen selection decision.

## Search and replay notes

Use the same pinned upstream bank generator as in [run.md](run.md), with
requested widths 4, 96, 192 and 256 replacing 8, 16, 32 and 64 in the local
research copy. For addresses 50448–51647 verify the source, seed, active
shape and raw array hashes. The 900 wide requests produced 896 active widths
above 64. Use the existing weighted schedule at offset 44448, retain upstream
features, apply the curved response per family, then score with unchanged
features, context 614 and the usual ExtraTrees gate. Keep every failure.

Assign successive blocks of 12 to the three development inventories in
rotation. For each of the four plans replace 10, 20 or all available
blocks (34, 33, 33) of regular proposals. Drop the first corresponding
blocks of a permutation of 200 seeded by 36901 plus zero-based inventory
index. Rank the three accepted pools separately using the plan's relative
selector, limiting neighbors to pool size minus one. Maintain the same
two classification tables per regression table in each allocation.
Small and big indicate total deliveries from the requested narrow and
wide pools. The regular pool supplies the rest.

| Blocks | Narrow totals | Wide totals | Passing / searched |
|---|---|---|---:|
| 10 | 0 to 24 by 6 | 0 to 60 by 6 | 51 / 220 |
| 20 | 0 to 36 by 9 | 0 to 72 by 9, 90, 114 | 46 / 220 |
| 33–34 | 0, 9, 18, 27, 36, 54, 72, 90 | 0, 9, 18, 27, 36, 54, 72, 90, 120, 156, 192, 228, 258 | 28 / 416 |

The initial maximum of 264 was infeasible with 86 accepted wide regression
tables in two inventories. A 12-neighbor setting also exceeded small pools
in the ten-block screen. Both interrupted runs were excluded and rerun
with the listed limits. Of 856 settings, 125 cleared ET, weak, primary and
lower-tenth checks on all six panels. Among all 856, 303 were undominated
over the nine open metrics. Among passing settings, 66 were undominated.
The best TabArena score without gates was 50.415 of 51 and missed synthetic
coverage. Independent scalar calculations checked the best passing TabArena
setting at each allocation on all six panels.

## Partial replication

[Per-panel results](width-followup.json) use 480 new auxiliary draws at
87648–88127, sorted from the first 480 addresses of the schedule at offset
81648. Use 240 per inventory, or the first 120 per inventory for the OpenML
setting. Use seeds 36904 and 36905 to replace 20 or 10 blocks respectively.
These comparisons reuse regular proposals and reference panels 36840–36870.
The OpenML example was checked after the TabArena example. Neither qualifies
as an independent confirmation of the expanded search.

| Allocation | Worst primary % | Worst lower tenth % | TabArena | OpenML | Local rows |
|---|---:|---:|---:|---:|---:|
| 0 + 90 | 86.30 / 85.30 | 83.67 / 83.99 | 33.35 / 13 | 280 / 92 | 9.03 / 0.47 |
| 24 + 30 | 89.44 / 85.30 | 86.67 / 84.98 | 29.17 / 13 | 320 / 97 | 9.17 / 0.60 |

Keep 24 + 30 as the width challenger. It also covers 63 of 72 CC18
profiles and 49 / 25 BeyondArena profiles. The 90-wide example misses
classification stability. Both require new inventories, a supported width
path, regression checks, actual feature comparisons and throughput
measurements before a production decision.
