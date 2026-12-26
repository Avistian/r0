# Stage 4 research plan

## Keep the end of Stage C

Preserve both trained specialists, both optimizer states, the table schedule, the inference recipe and a verified evaluation of Stage C. Any continuation gets a separate output directory. Stage C remains the default. Stage 4 is a research option. There is no authorization here for training on real data, downloading tables, booking compute or changing the running campaign.

## What the experiment should answer

A model can underpredict rare outcomes for several reasons. It may rank positives below negatives, put too much confidence in noisy support labels or apply a threshold that poorly reflects class frequencies. Each has a different remedy. A higher recall from predicting positives more often can hide a worse model.

1. **Check ranking.** Measure per-table ROC-AUC and average precision, lift over prevalence, and recall at a predeclared false-positive rate. Report how many queries contain both classes. Preserve all proper losses even if ROC-AUC is undefined.
2. **Check probabilities.** Keep the original Skill, log-loss and Brier score. Show reliability plots by prevalence, minority support count, feature mix and missingness. Keep the primary decision rule unchanged.
3. **Check actual decisions.** Count hits, misses and false alarms, the macro average of recall, the pooled rates, and the number of constant predictions. For a threshold diagnostic, fit only on an inner support split and evaluate on untouched queries. Report that variant separately.
4. **Separate capacity and data problems.** Compare clean and deliberately degraded synthetic twins from the same functions, varying only support-label reliability or missing cells. Include clean, ambiguous controls so that healthy uncertainty does not get removed. Use each graph in a single split. Hidden queries never influence adaptive sampling.

## Build a genuinely separate corpus

The working goal is 40–60 independent training sources and 20–30 sources kept aside for transfer. These are planning targets. Power will depend on paired variation across sources and the minimum effect worth paying for. Count one collection once, including all of its years, tasks, horizons, augmentations and repackagings. Group related publishers and shared entities conservatively.

- Prefer eight or more domains. Seek recorded rare events, ordinary binary tasks and multiclass controls. Track numeric, categorical, mixed, wide, sparse and missing data separately. Preserve naturally occurring prevalence. Require useful input fields available before the outcome and enough independent events for the intended context sizes.
- Use only publisher metadata during discovery. Assess license, attribution, model-use rights, provenance and privacy before obtaining data. Real-data training would require a separate project decision. No source on this list is approved. Reject an unknown origin that cannot be resolved.
- Exclude the development collection, external validation collections and derivatives of any protected benchmark. Keep the independent 71-table and owner reporting sets sealed. Never inspect a reporting set to improve the candidate screen. Use its approved identifiers and source metadata only.
- After authorization, check pre-existing fingerprints and source lineage before accepting a table. Compare normalized schemas, duplicate rows, repeated entities, shared data dumps and label relationships across proposed splits. Use sequence, location or event blocks where needed. Keep linked cases, subjects, users, devices, campaigns and close relatives together.
- Pin a data revision, stable target, units, explicit unknown labels, censoring, cutoff, partitioning and retention terms. Log refusals with reasons. Inspect cardinals, missingness and rare counts using only an allowed discovery partition. Stop if apparent size is driven by repeated measurements, or feature availability at prediction time is unclear.
- Where timing matters, earlier support labels must be observable before the query time. Fit imputation, transforms, dictionaries and any feature selection on support only. Drop direct target proxies, outcome-derived aggregates, free text, identifiers and personal fields. For diagnostic controls, inspect predictability from missingness and from identifiers separately on approved discovery data.
- Split entire independent sources before scoring a single candidate model. Use grouped validation within the training pool for decisions. Freeze each continuation and a single reporting rule before revealing the reserve. Once a reserve has informed iteration, it becomes development evidence. Use fresh sources for another confirmation.

## Compare three matched continuations

Use the same C classifier, inference settings, schedule by tables, number of optimizer calls and per-source accounting for each arm. Leave regression unchanged and check its model digest. The first experiment would use the same seven ordinary synthetic updates for every candidate-specific update, with synchronized tasks, shapes and update order where feasible. This 1-in-8 proposal is a starting point for the later experiment. It does not change current sampling.

| Arm | Eighth update | Question |
|---|---|---|
| A | Another ordinary synthetic batch | How much does extra compute alone help? |
| B | Synthetic examples targeting sparse minority support, label uncertainty and absent cells, with clean controls | Can a change to the prior or task difficulty close the gap? |
| C | A source-balanced real batch drawn only from a new, authorized training pool | Does exposure to real joint distributions improve transfer beyond A and B? |

Keep the real-data share modest and track exposures per source, entity and function. Use the same regularization and learning-rate policy across arms. If a shape or task cannot be matched, log and remove that comparison before seeing outcomes. Start with a low-spend screen only if separately approved. Repeat promising results across independent seeds from the common parent. Show costs, tables, queries, updates and compute together. Compare at equal updates, then at equal spend.

## Decide before looking

Choose the primary comparison inside the training pool and state the minimum worthwhile improvement before the reserve is unsealed. Test the frozen winner against the ordinary continuation and the untouched C baseline using paired source-level intervals with variation across seeds. Weight domains and report per-source effects, leave-one-domain-out sensitivity, pooled secondary metrics and the number of true independent sources. A confidence interval over millions of correlated rows is misleading. Correct for multiple primary comparisons if more than one candidate reaches the reserve.

Keep C when the effect is uncertain, concentrated in one family, driven by threshold changes, harmful to common classes, associated with higher false alarms or worse probability quality, or lost on long contexts. Recheck multiclass, regression, 4k, 25k and 60k contexts, feature-width extremes, budget and latency before promotion. The existing external panel stays observational. The final reporting panels stay sealed until the model is fixed.

## Why source diversity matters

The [Real-TabPFN study](https://arxiv.org/html/2507.03971v1) offers evidence that continued training on real data can help a pretrained model. Its training and evaluation datasets, normalization and model differ from this setup. The result gives a reason to run a controlled experiment. [Mitra](https://arxiv.org/html/2510.21204v1#S4.SS6) also reports adaptation to individual tasks. That asks a different question from whether a single continuation transfers to unseen sources.
