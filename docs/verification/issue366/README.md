# Which mixture can enter the architecture comparison?

> [Current acceptance review and learner handoff](handoff.md)
> **[GO for the revised split on the paired CPU screen](search/strata/paired-results/README.md)**. All 32 fresh references passed. Production integration and learner evidence remain open. The HOLD below describes the original profiles.

> **Update** See the [representative inventory and open-data frontiers](search/selection/README.md) and [single-panel fallback](search/robust/README.md). The original measurements below remain unchanged.

**HOLD.** The 55% core mixture restores much of the control's missing support.
It still misses both support targets, and 116 of its 440 external classification draws
are weak. Even perfect supplements would leave 116/800 = 14.5% weak at these
observed core outcomes. Reweighting the supplements alone cannot reach 3%.

[Issue 366](https://github.com/Avistian/r0/issues/366) · [Frozen recipes](manifest.json) ·
[Full scorecard](summary.json) · [Families](families.csv) · [Task × width](shapes.csv) ·
[Replay cards](cards.json) · [Content and label checks](observations.json) ·
[Offline reproduction](run.md)

## Decision on the four distributions

| Profile | Scored / proposed | Delivered | Classification coverage | Regression coverage | ET pass | Weak before ET | CC18 hits |
|---|---:|---:|---:|---:|---:|---:|---:|
| Required | ≥1,000 | — | ≥85% | ≥80% | ≥90% | ≤3% | beat reference |
| Equal 48 | 1,140 / 1,152 | 554 | 35.1% | 35.2% | 248/761 | 331/761 | 4/9 |
| External reference | 1,200 / 1,200 | 877 | 89.9% | 88.3% | 558/800 | 210/800 | 5/9 |
| Compact | 1,200 / 1,200 | 817 | 12.1% | 12.4% | 519/800 | 124/800 | 0/9 |
| Diverse | 1,200 / 1,200 | 833 | 69.4% | 74.8% | 511/800 | 172/800 | 5/9 |

- **Volume PASS** on scored tables. No profile delivered 1,000 accepted episodes.
  The support comparison uses matched subsets described below.
- **Targets HOLD.** Argmax raises the conditional ceiling from .483 to 1 on
  560 compact classification draws with probabilities. The ceiling is conditional on
  the original signal, before lossy feature observation. Weak share is still 15.5%.
  Native labels and direct outputs without probabilities keep their original law.
  Blank ceiling cells mean unavailable. Temperature zero selects argmax, values in
  (0,1] sample rescaled probabilities, and None keeps source samples.
- **Core HOLD.** Diverse proposed 660/1,200 external graphs and delivered
  481/833 = 57.74% after filtering. Reconstructed I2 median generation was
  4.243 seconds across 80 attempts against ≤0.75 seconds. The external
  reference's 0.078 seconds cannot clear this gate.
- **Observation PASS for implementation, realism HOLD.** The compact mean
  effective-rank fraction was .502 vs .754 for the control. Missing values averaged
  3.86% vs zero. The change combines family selection, correlation, discretization
  and corruption. Causal extensions use the same observation layer when explicitly
  selected through the candidate interface. The equal control stays unchanged.
- **Filter HOLD.** The [external oracle](compare.json) agreed on 60/60 matched
  contexts. No profile clears the classification rate. The first 50 scorable
  reconstructed regressions include 11 with GBDT lift below .15, only two retained.
  Across all 80 attempts, 21 hit resource caps, three timed out, one failed
  numerically and one overflowed in the filter. Of 54 scored, 45 passed.
- **Support HOLD.** Only the reference clears both accepted support floors.
  Diverse adds 36.7% classification and 40.3% regression outside-learnable mass.
  It gains credit-g but loses car relative to the reference. The nine cached
  CC18 feature panels are incomplete. TabArena and full CC18 remain NOT_RUN.

The historical walkthrough and this bounded diagnostic use different probes and
support metrics. Comparing their percentages as a controlled improvement would be
misleading. These are exploratory point estimates. Training consumption, model
transfer and the best architecture are NOT_MEASURED. No production default,
official adapter pin or hosted configuration changes here.

## Why these eight slots?

Each family gets the same 2:1 classification/regression mix and equal requested
widths. Counts below include both tasks. Classification failures are visible in
the family ledger. Costs include failed attempts and the observation/filter step.

| Compact slot | Weight | Accepted | Worker s | Question and alternative |
|---|---:|---:|---:|---|
| Grouped | 15 | 165/180 | 24 | Grouped effects give a cheap anchor. Single linear is the simpler ablation. |
| Quadratic | 10 | 71/120 | 19 | Pair interactions isolate curvature without higher polynomial tails. |
| RFF | 10 | 35/120 | 33 | Smooth random features avoid full GP cost. First removal candidate given poor retention and overlap with residual. |
| Residual | 15 | 159/180 | 51 | Skip paths retain a strong classification signal, with 3/120 weak. |
| Dense | 10 | 91/120 | 33 | Depth without skips tests whether residual paths matter. Sparse variants were weak in control. |
| Direct forest | 15 | 126/180 | 108 | Fixed partitions contrast with a fitted population. Watch 33/120 weak classifications. |
| Soft tree | 10 | 50/120 | 28 | Smooth routing separates threshold effects. Low retention argues for a hard-tree ablation. |
| Fitted GBDT | 15 | 120/180 | 105 | Fitted population and boosting differ from direct partitions. The cost warrants a matched comparison. |

Diverse adds periodic response and reduces all eight weights to fit the 45%
supplement. The GP control cost over 450 worker seconds with zero retained.
The full catalogue remains available. These weights are hypotheses, with no
optimization on learner results. Retain the graph anchor and test whether the
observation layer hides needed signal before proposing another mix.

## What was measured?

```text
profile + address → family × task × width → raw draw or refusal
  → features and labels → context ET → rejected or delivered Episode
                      ↘ held-out probes for audit only
```

All scored tables have 1,024 rows, 614 context and 410 scored query rows.
Thus task shares equal row and query shares within each scored or delivered
population. Requested row counts are attempts × 1,024. A refusal supplies zero
rows. Use worker_s and accepted_s to calculate compute shares using the corresponding
profile total. These are summed per-worker elapsed times, excluding bank writes,
probe scoring and unused native slots. Postprocessing includes bank reads and
episode construction on acceptance. Peak KiB is the largest worker high-water
RSS, including earlier jobs in that process. Throughput is delivered episodes per
worker second, including rejected work. Queue, cache and training were bypassed.

The reference runs upstream graph_scm from the archive pinned in the manifest,
with graph screening enabled and upstream dataset screening disabled to expose
the pre-filter population. Internal upstream retries are opaque. Each proposal
uses one CPU table. Active widths can be smaller than requested. The r0
reconstruction retains r0 graph semantics, budgets and RNG, restores the 2–32
node proposal range, uses 1,024 calibration rows and applies categorical observation
externally. The projected categorical law samples a clipped uniform fraction and
log-spaced vocabulary limits. It uses context quantiles and does not establish
categorical feedback inside a source graph. The native vocabulary is bounded by
10. r0 requests 2 through 10 classes uniformly before materialization.

Supplemental continuous columns mix their standardized values with shared anchors,
then use categorical quantiles, skew or heavy tails and optional MCAR or
feature-dependent masks. Query rows never fit scales, edges or the eligibility
gate. ET uses a 25-tree depth-six bootstrap regressor with OOB predictions and a
200-resample improvement test at .05. Constant targets or inputs fail. Query
labels never decide eligibility. GBDT, trees, ridge and nine-neighbor probes
report one minus query error divided by the context-majority or context-mean
predictor's query error. Error is misclassification or MSE. Zero baseline error
or constant context gets zero lift. Weak classification means GBDT below .02.

Support compares each profile against independent external addresses 2400–3599.
Within each task and phase, subsample without replacement to the smallest pool,
seed 366. Before filtering this gives 761 classification and 379 regression
tables per profile, afterwards 248 and 298. Standardize by anchor deviations
with fixed floors in report.py. Inputs are active width, entropy rank fraction,
low-cardinality fraction, median distinct fraction, missingness, tails, skew
and correlation. An anchor is covered if its nearest candidate falls within
the distance to its third other anchor. Reverse inclusion compares each
candidate to its nearest anchor's radius. Outside-learnable mass counts outside
points with .02 ≤ GBDT ≤ .98 over the whole matched sample. Real feature panels
use the same local anchor radius and classification candidates. No real rows,
targets or model outputs enter a generator.

## Breadth and review

The scorecard reports occupied cells, exp(entropy), inverse collision probability,
largest mass and discovery curves at successive sample counts. Structural cells
use family, task, width, any missingness, categorical thirds and rank quarters.
Behavioral bins use task, width and four probe scores clipped to ±1 in .2 steps.
These coarse proxies cannot identify unique latent mechanisms or prove redundancy.

- Replay compact 0, accepted soft tree, and compact 1, rejected quadratic.
  Control 32 refuses graph product construction at the aggregate resource limit.
  The freeze command rechecks these from source, including the refusal text.
- Compact 8 and 16 are accepted RFF and residual draws. GBDT lifts .323 and .319,
  with all four probes in matching bins. Both are width-eight classification.
- All 5,994 scored observations reproduced their identities from saved raw inputs.
  No within-profile exact tensor duplicates appeared. Compact and diverse share
  120 supplemental contents through paired addresses. Treat contrasts as paired
  where they overlap. No anchor content was shared. Accepted compact draws include
  16 with a query class absent from context. Class vocabularies come from source
  declarations. Never infer them from query labels.
- Reserve width 128 and both soft-tree and fitted-GBDT × 4,096-row combinations
  outside these recipes for transfer. Their admission is unverified. Common
  measured support is the four requested widths 8/16/32/64 at this split and both
  tasks. Do not treat already inspected controls as unseen regimes.

The [source and composition ledger](scope.md) records remaining qualification work.
