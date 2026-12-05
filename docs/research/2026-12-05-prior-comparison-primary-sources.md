# Evaluating synthetic priors: primary sources and proposed evidence gates

Date: 2026-12-05. Status: research and experiment-design recommendations only. No training, evaluation, data downloads, cloud calls, or benchmark measurements were performed.

## Primary-source findings

- **TabPFN's original framing:** a pretrained PFN approximates Bayesian inference under its synthetic prior; the prior includes structural causal models and a preference for simple structures. Its original empirical claims concern small numerical classification datasets, not arbitrary regression, relational, or large-table workloads. [Original paper, abstract, version 6](https://arxiv.org/abs/2207.01848v6).
- **TabPFNv2:** the Nature paper describes a model learned across synthetic datasets and evaluates classification and regression. This is a distinct reference from the original classifier; a comparison must identify the actual model version. The publisher's indexed abstract/method excerpts were accessible during this research, but opening the full article failed, so detailed reproduction settings were not verified here. [Nature paper](https://www.nature.com/articles/s41586-024-08328-6).
- **TabICLv2:** Section 7 reports architecture–prior interaction: the newer architecture performs poorly with the old prior, while the old architecture does not fully benefit from the new prior. Its ablations differ from the official checkpoint in training duration and attention-head settings. The ablation evaluation uses development datasets previously used for TabPFNv2. Consequently those results support within-study comparisons, not untouched evaluation of a new selection procedure. Section 8 leaves distribution shifts to future work and restricts distributional-regression evaluation to toy datasets. [Paper v1, Sections 7–8](https://arxiv.org/html/2602.11139v1#S7).
- **Paper/code mismatch matters:** the official TabICL repository now documents on-the-fly prior generation and says released v2 checkpoints did not enable the cautious weight decay described in the paper. This is a live repository observation, not an immutable version pin. [Official repository, pretraining instructions](https://github.com/soda-inria/tabicl).
- **Statistical comparison:** Demšar recommends paired Wilcoxon signed-rank tests for two classifiers across datasets, and Friedman with appropriate post-hoc comparisons for multiple classifiers. This does not justify treating repeated splits or training seeds as independent datasets. [JMLR primary paper](https://jmlr.org/papers/v7/demsar06a.html).
- **Selection bias:** Cawley and Talbot show that optimizing a noisy model-selection criterion can itself overfit, with effects comparable to differences between algorithms; ordinary evaluation practices can then give optimistic comparisons. Synthetic-only parameter training does not remove this selection mechanism. [JMLR primary paper](https://www.jmlr.org/papers/v11/cawley10a.html).

## Current r0 protocol boundary

The current [issue 25 specification](../specs/0025-evaluation-protocol.md) remains pending human acceptance/admission. It specifies one development and one milestone dataset per task type, with three potentially overlapping context draws on fixed queries. It expressly forbids population significance and dataset-level uncertainty claims. TabPFN v2 is pinned and descriptive-only: its outputs cannot improve or select r0 training/models. Its specific metrics, aggregation, failure rules and resource limits govern that protocol; generic alternatives below do not replace them.

Accordingly, the inferential procedures and expanded benchmark design below are **conditional recommendations for a separately revised, human-frozen protocol with enough independent datasets**, not requirements or authorization to widen current tickets. Within the current protocol, retain the three scores, mean and range; call conclusions context sensitivity on named datasets. Do not select priors using TabPFN output gaps. Selection may use permitted r0 development evidence, with TabPFN comparisons reported separately. Protected evaluation files remain untouched.

## Proposed design for r0 (recommendations, not reported paper results)

### Define two separate questions

1. **Prior contribution:** does changing the generator improve a fixed learner under a declared resource constraint?
2. **System competitiveness:** does the resulting r0 system compare well with a pinned TabPFN baseline under declared inference conditions?

A released TabPFN checkpoint answers the second question. It is not a controlled prior ablation: architecture, pretraining history, optimization and preprocessing differ. Keep binary classification, multiclass classification and regression visible separately before any aggregate. Include dataset-size and feature-type slices only when specified before results are examined.

### Freeze a reviewable experiment manifest before execution

Record generator source commit, complete resolved configuration, corpus or stream identity, RNG policy, model commit, checkpoint hashes, task mix, shape schedule, optimizer/schedule, target transforms, batch definition, preprocessing, split IDs, metrics, tuning allowance, resource caps, stopping rules and expected output artifacts. Pin each external baseline's package, checkpoint, preprocessing, ensemble count and task support. Name any unverified baseline pretraining provenance `UNKNOWN`.

For a future expanded protocol, define a primary contrast and practical improvement margin before seeing outcomes; the current protocol sets no numerical TabPFN closeness margin. Determine repetitions and attainable uncertainty from the authorized budget and pilot variability; do not invent a universally sufficient seed count. A single training seed may support a pilot finding but cannot establish robustness to pretraining randomness.

### Compare under explicit budgets

Use the same architecture, initialization-seed schedule, optimization, preprocessing, shape curriculum, task mix and evaluation splits for the first prior-only experiment. Change one named prior dimension or compare clearly specified mixtures. Match optimizer updates and task/row exposure when isolating a statistical effect; record accepted and attempted generation counts because rejection filters change both the distribution and cost.

Run a separately labeled end-to-end budget comparison if efficiency is part of the claim: include generator CPU/GPU time, failed/rejected draws, storage/I/O, model training and evaluation. Equal optimizer steps, equal tasks, equal FLOPs and equal wall-clock time are different controls and usually cannot all hold simultaneously. Declare the primary control and report the remaining resources. If exact FLOPs are unavailable, mark them `NOT_MEASURED` rather than equating time with FLOPs.

Keep model/optimizer tuning fixed in the isolation experiment. A follow-up with separately tuned candidates needs the same search budget and selection protocol per candidate. Shortlist on development data; reserve a small architecture-by-prior crossing for finalists to detect interactions. Do not interpret one fixed-architecture result as a universal ranking of priors.

### Separate inspection, selection and final evaluation

Use three evidence layers:

| Layer | What it can establish | What it cannot establish |
| --- | --- | --- |
| Generator inspection | Supported mechanisms, realized distributions, stable serialization/replay, generation cost, degenerate/failing task rates | Real-data predictive quality |
| Development comparison | Learning curves and candidate selection under a specified learner/budget | Unbiased final performance after repeated selection |
| Locked held-out evaluation | Performance of the already selected system on the declared cohort | General superiority outside that cohort |

Before any final score is exposed, freeze candidate selection and document dataset lineage. Separate development and held-out datasets at source/family level where variants share records or provenance; distinct IDs alone are insufficient. Retain a contamination ledger covering direct real-data training, real-data filtering or prior fitting, hyperparameter/architecture selection, repeated leaderboard inspection and overlap between benchmark variants. Report uncertainty where upstream checkpoint histories are unavailable.

Within each evaluation dataset, fit transforms only on permitted context/training information. Never let test targets affect feature construction, filtering, checkpoint selection or normalization. For relational/temporal tasks, use the repository's strict seed-time rule and source/entity-aware splits as appropriate. Do not silently substitute random row splits for the intended deployment task. If a final result prompts another design change, mark that cohort as development for subsequent claims and obtain a new authorized final protocol.

### Statistical reporting and failures

Retain raw per-dataset, per-split and per-training-seed scores, predictions where permitted, runtimes and failure reasons. Pair candidate comparisons on identical datasets and split IDs. Aggregate repeated splits within dataset; preserve separate training-seed variability. For uncertainty across dataset families, resample independent families/datasets as clusters, not individual rows or folds. With too few independent clusters, explicitly limit inferential claims.

Report paired effect sizes, uncertainty intervals, wins/ties/losses and task-specific summaries. Define ties and metric direction in advance. Do not average raw metrics with incompatible scales. Only under an expanded, accepted protocol permitting inferential analysis, if applying significance tests, verify their assumptions, declare the comparison family and correct multiplicity; retain exploratory contrasts as exploratory. A nonsignificant difference is not evidence of equivalence or noninferiority.

Predeclare timeouts, memory failures, unsupported task shapes and missing predictions. Report coverage over the full intended cohort and an explicitly labeled common-support comparison. Avoid silent dropping or fallback-model substitution: these can change the evaluated system. Store failure-inclusive tables even when a successful-subset table is useful.

## Feasible gates and retained evidence

| Gate | Required inspectable evidence | Stop/limitation state |
| --- | --- | --- |
| Source/config | Immutable manifest and source-to-mechanism map; reviewer can inspect concrete configurations and sample provenance | `PENDING` if source identity/config is incomplete |
| Generator | Saved representative samples, plots and realized mechanism/failure counts; an independent manual or analytical check of selected mechanisms, beyond test passes | `REJECT` for impossible labels, broken laws or unexplained filtering; predictive value remains `NOT_RUN` |
| Development pilot | Matched-budget receipts, paired score table, learning curves and failure accounting | Pilot only if repetitions/coverage are insufficient |
| Selection freeze | Written finalist rule, lineage/contamination ledger, split manifest and held-out access boundary | `PENDING` if selection leaked into final evaluation |
| Held-out comparison | Raw results plus aggregation script, pinned baseline and resource/coverage table | `NOT_RUN` until separately authorized execution; `UNKNOWN` for unverifiable upstream exposure |
| Claim review | Evidence linked to the exact claim and source/checkpoint identity | Narrow claim to observed task families and budgets; preserve earlier failures |

These gates are proposed acceptance evidence, not proof that r0 currently satisfies them. Thresholds, budgets, datasets and TabPFN version remain decisions to freeze explicitly. Follow current repository policy: synthetic-only pretraining, TabPFN as baseline only, no direct cloud execution or data downloads, and no agent changes to protected evaluation files. This note does not authorize runs or changes to the frozen suite.

## Additional evidence and tracker handoff

[O'Prior v2 §3](https://arxiv.org/html/2605.18971v2) compares priors with a fixed learner and training budget and reports component ablations. Its full curriculum does not uniformly beat the best static variants in Table 2. This motivates testing component opportunity cost and interactions, rather than assuming that combining more mechanisms improves training. Those reported scores are not r0 evidence, and that paper's budget is not an r0 default.

[TabArena](https://arxiv.org/abs/2506.16791) describes a maintained benchmark and examines validation and ensemble budgets. Its changing versions motivate pinning the actual benchmark snapshot and inference/tuning allowances. Selecting TabArena or any expanded cohort would require a separate protocol proposal under current repository rules.

The detailed implementation/acceptance plan is published in [issue #36](https://github.com/Avistian/r0/issues/36), with coordinated additions to [#19](https://github.com/Avistian/r0/issues/19), [#33](https://github.com/Avistian/r0/issues/33), [#34](https://github.com/Avistian/r0/issues/34), [#35](https://github.com/Avistian/r0/issues/35), [#37](https://github.com/Avistian/r0/issues/37), and [#38](https://github.com/Avistian/r0/issues/38). Exact full-body drafts are retained in [prior-comparison-issue-updates](prior-comparison-issue-updates/README.md). This adds planning requirements to open issues without reopening historical implementation issues or replacing the existing evaluation protocol.
