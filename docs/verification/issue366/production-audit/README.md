# Which checks survive filtering and selection?

**Keep the revised split for learner comparison. Production remains on HOLD.**
Its classification coverage passed both thresholds on 10 of 32 references
after the quality filter and on all 32 after ranking. Ranking also dropped
every request above 96 columns. A successful coverage screen therefore
leaves gaps in the delivered mixture.

[Totals](totals.csv) · [Family shares](families.csv) · [Task and width](shapes.csv)
· [Conditional ceilings](ceilings.csv) · [Stage coverage](support.csv)
· [Source digests](sources.json) · [Acceptance review](../handoff.md)

## 1. Targets and learnability

| Profile | Proposals | Scored | Accepted | Delivered | ExtraTrees pass | Weak classification before filter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Equal 48 | 1,152 | 1,140 | 554 | 554 | 248/761 | 331/761 |
| External reference | 1,200 | 1,200 | 877 | 877 | 558/800 | 210/800 |
| Compact | 1,200 | 1,200 | 817 | 817 | 519/800 | 124/800 |
| Diverse | 1,200 | 1,200 | 833 | 833 | 511/800 | 172/800 |
| Revised split | 19,200 | 19,200 | 19,126 | 16,128 | 13,152/13,184 | 54/13,184 |

**PASS on revised classification quality.** The pass rate was 99.76%
against 90% required. Weak classifications fell from 54/13,184 (0.41%)
before filtering to 33/13,152 accepted and 20/10,464 delivered. The
3% limit applies before filtering. Every [original profile](../README.md)
missed both quality thresholds. The original profiles use one panel each.
The revised split pools 16 inventories of 1,200 requests each. The two
references assigned to each inventory reuse its deliveries.

**Conditional ceilings are only partially observable.** The [family table](ceilings.csv)
gives the mean of each table's rowwise maximum source probability,
before and after the target policy. The script independently checks
1,489 probability-bearing classifications across the original profiles
and 15 more in the separate I2 witness against retained arrays.
Equal 48 preserved sampling on 681 tables (mean 0.4315). Argmax raised
the conditional ceiling from 0.4833 to 1 on 560 compact tables and from
0.4771 to 1 on 248 diverse tables. This measures the target law before
lossy feature observation. It cannot certify learnability from the visible
features. Direct labels, native targets and the revised response laws
lack class-probability arrays. Their ceilings are **unavailable**.
A zero known count and `NA` preserve that distinction at each stage.
The profile choice does not change the global production default.

## 2. Response mixture and core speed

**PASS for the revised response shares.** The graph family supplied
11,520/19,200 proposals (60%), 11,462/19,126 acceptances (59.93%) and
9,600/16,128 deliveries (59.52%). Of the deliveries, 8,064 retained the
native response and 1,536 used an augmented graph response. Six alternative
response mechanisms supplied the remaining 6,528. All use features from
the [pinned upstream generator](../search/strata/paired-results/recipe.json).
The original diverse profile delivered 481 external tables out of 833.

**HOLD on reconstructed I2.** Its separate [regression diagnostic](i2-regression.csv)
took a median 4.243 seconds across 80 attempts against 0.75 seconds
required. It had 26 failures, nine filter rejections and 45 deliveries.
The upstream median of 0.168 seconds on the revised split measures
a different generator.

The [separate classification witness](i2-classification.csv) matches the
[frozen I2 ledger](../search/weighted/short/i2.json). Of 24 attempts,
nine hit resource limits, 15 were scored, 12 passed and three were weak
before filtering. This yields 80% pass and 20% weak among scored draws.
The three filter refusals were two constant targets and one unpredictable
target. Argmax raised the conditional ceiling from 0.486 to 1. Neither
this small diagnostic nor the regression probe enters the official
core totals. The CSVs label these diagnostics `i2-clf` and `i2-reg`.

## 3. Feature and shape diversity

**HOLD on generality.** The [observation summaries](features.csv) and
[family breakdown](family-features.csv) use context-only measurements.
The revised split proposed 375 tables with more than 64 active features,
accepted 359 and delivered 144. All 144 came from 96-column requests.
Across six cells requesting 192, 384 or 512 features, **109 of 112
passed the filter and zero were delivered**. The selector retained
72 tables with fewer than five active features and 48 with missing
values. Their selection rates differ from the quality filter's rates.

Mean effective-rank fraction changed from 0.589 to 0.579 in the revised
split. The compact profile started at 0.502 compared with 0.754 in
the control. Family mix and observation rules differ across profiles.
The categorical proxy counts columns with at most ten distinct observed
values. `missing` is the mean missing fraction. `corr`, `skew` and
`tail` use the [frozen descriptors](../../../../scripts/mixture366/measure.py).

## 4. Filter cost and hard regressions

**PASS for the recorded filter check. HOLD on hard-case retention.**
On revised regression the GBDT probe scored below 0.15 on 63/6,016
proposals, 30/5,974 acceptances and 19/5,664 deliveries. In the first
50 scorable I2 regressions, 11 were hard and two survived. See the
[matched response audit](../search/strata/paired-results/regression.md)
for changes before the filter.

The revised split spent 10,405.66 recorded worker-seconds across all
attempts. This includes 31.68 seconds on 74 rejected draws and 1,661.79
on 2,998 accepted draws left unused. The separate routing pass took
788.14 seconds, giving 1.441 deliveries per worker-second overall.
The [cost reconciliation](../search/strata/paired-results/history/costs.md)
distinguishes worker occupancy from parallel wall time. The
[scaling benchmark](../search/strata/paired-results/scaling/README.md)
measures a separate pipeline.

The timers omit final ranking, audit model scores and source archive
writes. The original postprocessing timer includes descriptor extraction.
The revised timer stops before extraction. Failed attempts include
available timings only. `peak_kib` is the largest reported process
high-water mark. No training consumption or billing is inferred.

## 5. Two-way synthetic support and real benchmarks

**PASS on the assigned delivered comparisons.** Freeze each accepted
anchor and use the same matched sample size and 20 subsampling seeds
for all stages. The [stage rows](support.csv) use 517–552 classifications
and 292–326 regressions per comparison. Each task must clear its floor
on both the first sample and the within-reference tenth percentile.
Minima below are across 32 references. Outside-learnable is mean
candidate mass outside the anchor's neighborhoods with GBDT score
between 0.02 and 0.98 inclusive.

| Task | Stage | Minimum | Minimum q10 | Passes | Outside-learnable |
| --- | --- | ---: | ---: | ---: | ---: |
| Classification ≥85% | Scored | 81.04% | 81.48% | 10/32 | 17.57% |
| | Accepted | 81.04% | 81.48% | 10/32 | 17.38% |
| | Delivered | 85.42% | 85.67% | 32/32 | 13.65% |
| Regression ≥80% | Scored | 81.16% | 79.42% | 31/32 | 14.63% |
| | Accepted | 80.48% | 79.08% | 31/32 | 14.53% |
| | Delivered | 81.19% | 81.40% | 32/32 | 12.47% |

**HOLD on uniform support and full real-data validation.** Across
[all inventory/reference pairings](../search/strata/paired-results/public/feasible/README.md)
the revision passed 493/512. The [paired catalog review](../search/strata/paired-results/README.md)
reports mean CC18 classification support of 44.11/72 versus 41/72 native,
TabArena classification 31.27/38 versus 29/38 and TabArena regression
11/13 for both. These are metadata checks. The full row-level benchmark
gate remains open. The [fresh supply refusal](../search/strata/paired-results/public/README.md)
also remains visible. Block 64 took 465.71 seconds of upstream wall
time and delivered zero under the original selector. Blocks 64–65
are separate diagnostics outside the totals here.

## Inspect a family × task × shape cell

| Profile | Classification | Regression |
| --- | --- | --- |
| Equal 48 | [1](control-classification-1.csv) · [2](control-classification-2.csv) · [3](control-classification-3.csv) | [1](control-regression-1.csv) · [2](control-regression-2.csv) · [3](control-regression-3.csv) |
| Reference | [Cells](reference-classification.csv) | [Cells](reference-regression.csv) |
| Compact | [Cells](compact-classification.csv) | [Cells](compact-regression.csv) |
| Diverse | [Cells](diverse-classification.csv) | [Cells](diverse-regression.csv) |
| Revised split | [Cells](revised-split-classification.csv) | [Cells](revised-split-regression.csv) |

All cells use 1,024 rows and 614 context rows. `width` is requested.
`active_mean` uses realized columns. Stage shares divide cell counts
by the matching profile total, including both tasks. Failed draws have
no probe score. Rejected means scored but filtered. Unused means accepted
but omitted by selection. Weak counts refer to classification below
0.02, hard counts to regression below 0.15. GBDT is mean normalized
lift. Learnable counts use the same inclusive interval as above.
The control had seven classification and five regression failures.
Counts and costs of failures stay in the proposal denominator.

## Reproduce from retained evidence

Use the existing verification environment, original v1 ledgers and
probability archives, the [I2 witness](../search/weighted/short/run.md)
folder and the paired overnight banks. Point `I2` at the retained witness
folder containing `classification.jsonl` and `i2/`. Choose a fresh
destination. No generator search, downloads or paid work are involved.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/src:$PWD/scripts/mixture366"
python scripts/mixture366/production_audit.py outputs/issue366-v1 \
  outputs/issue366-search/overnight "$I2" /tmp/issue366-audit
diff -qr --exclude=README.md docs/verification/issue366/production-audit /tmp/issue366-audit
```

The [script](../../../../scripts/mixture366/production_audit.py) reconciles
all 536 original request cells, eight I2 cells and 68 revised cells.
It checks each public delivery digest, reconstructs all proposal identities,
and matches the delivered support and q10 results. For address 605816
the stored precursor requested three classes. The frozen policy replays
its saved source with two classes. The script checks the resulting
identity, drops the replay timer and recovers the original timing as
the residual of the rounded inventory total. Family and shape records
independently constrain that residual to rounding precision.
