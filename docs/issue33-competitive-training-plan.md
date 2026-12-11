# Competitive training within a $1,000 planning ceiling

Status: planning only; no training, downloads, benchmark access, paid allocation,
or changes to protected evaluation are authorized by this document. It translates
section 4 and U1–U10 of the owner-supplied **r0 A100 throughput and verification v2**
report (11 December 2026) into experiments. Report measurements were not rerun here.
The report describes older source revisions; its executable tickets are proposals,
not replacements for repository policy or verified current capabilities.

Read alongside [production requirements](specs/0033-a100-production.md),
[delivery guide](issue33-production-supply.md), [evaluation protocol](specs/0025-evaluation-protocol.md)
and [requirements](requirements.md). Preserve synthetic-only training, all generator
families, explicit distribution versions, baseline-only TabPFN use, and the guarded
training workflow. Public benchmark work is a separate, owner-approved protocol;
it must not repurpose the protected suite or its holdouts.

## What the report establishes

| Evidence in the report | Interpretation for this plan |
| --- | --- |
| Small CPU profiles attribute 65–71% of graph generation time to repeated metadata walks. | A useful optimization lead on the reported cases. Profiling overhead and small sample counts prevent general throughput claims. Cache only with preserved admission semantics and lifetime-safe keys; do not remove replay verification to obtain a speed headline. |
| Example archives at 1,024 × 64 occupy about 0.525–4.844 MB; input conversion plus packing takes about 97 ms. | Historical measurements of specific families and an older input path. Remeasure exact current source and intended mixture. |
| A small r0/reference sample differs in easy-table share, effective rank and target statistics. | Exploratory distribution evidence, not proof that matching those marginal statistics improves transfer. Retain task IDs, probe configuration, sample counts and uncertainty. |
| A 26.4M-shaped model on 15–20M episodes fits selected FLOP/MFU/price scenarios. | Conditional arithmetic, not measured affordability or demonstrated quality. Count unique generated tables separately from reused episodes. |
| Graph generation ≤0.5 s, packing ≤5 ms, ≥15% MFU and ≥2% ensemble gain. | Proposed engineering/research targets, not observed outcomes or universally valid acceptance tests. |
| Leaderboard positions, provider prices and compatibility limits. | Dated external claims, not used as current facts here. Verify primary sources, versions, licenses and actual prices when preparing a run packet. |

No current market ranking or price is assumed in this plan. No external repository
code is imported. The report's approximately 190× generator comparison and claims
that all foundation models win on small tables are not conclusions of this work.

## Reconcile the report with the current branch

The branch already supplies grouped batched execution, scaled dot-product attention,
BF16 autocast on its A100 path, checkpointed attention computation, verified prepared
inventory and a lossless compact training format. These invalidate the report's
blanket statements that r0 lacks batching, SDPA and BF16. They do **not** establish
A100 memory fit, steady throughput, fused optimizer use, compiled execution, direct
tensor loading or predictive competitiveness. Full-block/embedding chunking now
passes small CPU output/gradient comparisons. Current candidate parameter counts
are 0.443M (pilot), 7.031M (small), 27.783M (medium) and 53.029M (target). These are
our implementation's counts, not the report's 26.4M architecture. Source identity,
CUDA correctness and hardware measurements remain required for each candidate.

Use the existing compact inventory before considering lossy transport. It preserves
float64 values and links files to retained replay archives. A proposed BF16 transport
format changes numerical data and needs a separately versioned contract and learning
ablation. BF16 has seven explicit fraction bits (eight significant bits including
the leading bit); a blanket relative-error bound is unsuitable at zero and around
underflow. Context standardization does not solve those cases. Specify combined
absolute/relative tolerances, missingness, finite ranges and overflow behavior.
Converting arbitrary float64 targets to float32 cannot satisfy “y exact.” Keeping
FP32 master weights while using BF16 compute is a different decision from lossy
storage. A 0.135 MB raw-array estimate also excludes variable metadata, masks,
indices and receipts; it cannot guarantee every family's stored size.

Replay from a seed alone is insufficient. Bind generator revision, complete request,
random-stream/version semantics, runtime/dependency environment, task identities and
hashes, and retain required artifacts. Do not silently adopt U1's 1% replay-audit
proposal: the existing verification contract remains in force. Any future reduction
needs an explicit reviewed contract, independently checked samples and retained
unaudited status; a sampled audit cannot certify all tasks.

Retain supported smaller domains for expensive exact methods. U2's universal
all-family shape targets conflict with those domains. Report supported and unsupported
cells explicitly instead of raising every cap or replacing refused draws. Memory
estimates calibrated to a few observed RSS values cannot guarantee future safety;
retain reserves and stop on unexpected failures.

## Experiment sequence and decisions

1. **Freeze the local engineering packet.** Record source and environment, manifest,
   exact model/configuration and parameter count, family/shape frequencies, precision,
   batch and accumulation rules, prepared bytes and recovery identity. Run local
   correctness, lossless transport, replay and interruption checks. Benchmark the
   intended mixture, separating generation, serialization, validation and reading.
   Distinguish completed engineering from target-hardware `PENDING` results.
2. **Freeze a synthetic quality benchmark.** Partition train, development and sealed
   synthetic test tasks before generating views or fitting probes. Group common
   mechanisms/parent tasks together, including all reused splits and permutations;
   disjoint seeds alone do not rule out common-table leakage. Include regression,
   binary and multiclass tasks, all retained families, several context lengths,
   feature counts, category/cardinality and missingness regimes, and declared
   distribution shifts. Report per-stratum counts, loss and uncertainty as well as
   an aggregate with fixed weights. Synthetic transfer is distinct from real-data
   performance. Test query labels remain scorer-only; choose settings on development.
3. **Qualify the target supply and learner together.** The owner starts a capped
   run through the guarded workflow only after reviewing a concrete packet. Measure
   end-to-end tables/s, query targets/s, useful cells/s, input waits, actual peak host
   and GPU memory, compilation/startup, checkpoint time and whole allocation cost.
   Use the same family/shape distribution and transport as planned training. Start
   large shapes at microbatch one; batch 64 is a candidate for small shapes, not a
   universal setting. Effective batch via accumulation is not a resident batch.
4. **Run bounded, controlled ablations.** Use a small model and fixed development
   tasks, evaluating one change at a time: unchanged mixture versus difficulty
   weighting/filtering; fresh tasks versus reuse factors 2 and 4; original versus
   learnable-tail/rank mixture; and one versus multiple inference views. Match
   optimizer updates/episode exposure for scientific comparisons and report
   equal-total-cost comparisons separately. Log rejected generation, probe cost and
   unique-task counts. Do not confound every proposed change in four expensive
   architecture runs. The report's 2M-pool and 5M-episode gates remain optional
   scenario sizes, to be reduced to the measured budget.
5. **Choose scale from measured learning curves.** Compare a smaller candidate with
   the approximately 26M candidate using observed validation gain per total dollar,
   not parameter-count resemblance. Keep approximately 50M as an explicitly costed
   alternative; matching a published architecture does not reproduce its prior,
   optimization, implementation or predictive quality. Select a finite segment and
   stop at its authorized cap. A 15–20M-episode run is a hypothesis, not a promise.
6. **Freeze and evaluate the final candidate.** Freeze checkpoint, inference views,
   transformations and calibration before any final benchmark access. Use only
   owner-provisioned data/weights with verified identities and an approved separate
   benchmark protocol. Declare common datasets, splits, metrics, tuning allowances,
   runtime and memory limits for all predictors. Do not compare unequal subsets as
   if they were paired results. Preserve #25 development/milestone roles and its
   baseline settings; a new tuned-GBDT study does not change that protocol.

A sealed synthetic test cannot remain a fresh holdout after repeated selection.
Archive every candidate's identity and development decision; report final test
failures without tuning against them. TabPFN outputs never select mixtures,
training examples or learner checkpoints, and are never filter/distillation signals.

## Curriculum and prior-quality hypotheses

Use the report's 91/7/2 small-to-large episode allocation as one explicit candidate,
with shape domains pinned per family. Also compare a simpler small-table curriculum
at equal measured cost. Preserve all supported families across the full schedule;
a small-table focus is not permission to remove expensive families silently.
Measure the cost of the large-row tail: its episode fraction does not equal its
compute fraction. Keep the 60K × 256 support envelope separate from a training
schedule emphasizing ≤100 features. Explicitly report extrapolation beyond training
width or context length; inference subsets do not reconstruct every interaction.

A context-only cross-validated tree probe may measure difficulty, but discarding
high-scoring tasks changes the prior and can remove valuable structure. Start with
recorded scores and bounded weighting; ablate removal under a new mixture identity.
Keep every proposed/rejected task receipt and rejection cost, and never retry a
refusal as an undocumented replacement. Probe accuracy and regression R² need
separate definitions, fold stratification rules and minimum support checks.

Low R² is not proof of useful hardness: it can mean irreducible noise, too little
context, a probe mismatch or learnable complexity. Separate these using declared
synthetic mechanisms, noiseless targets where available, more-than-one baseline,
and context-length learning curves. Adding Student-t noise with degrees of freedom
at or below two gives no finite variance, so naive variance/R² and sample-skew
criteria can be unstable. Tail transforms must preserve finite generated values,
use robust diagnostics, and specify whether the tail belongs to the signal or noise.
A ≥10% low-R² quota alone is not a quality gate.

Treat effective-rank ≥0.50, reference easy-share percentages and skew ranges as
exploratory targets, not acceptance thresholds. Reproduce sample definitions and
uncertainty first. A chi-square p-value >0.05 does not establish a uniform class law;
inspect the actual sampler and declared frequencies. Keep 2–10 classes as one
curriculum regime without dropping the supported 100-class envelope. Record explicit
coverage for classes above ten. Reference-distribution similarity is not downstream
utility and does not prove that 20M filtered episodes replace 35M unfiltered ones.

For reuse, all views stay within their source partition; record `(task_id, view_id)`,
reuse count and sampler state. No repeated source table within one optimizer update.
Fresh views can reduce producer cost but do not create independent tables, and feature
subsets can destroy the target's informative signal. Verify restart order and compare
performance against fresh tasks. Bound retained pool size using measured bytes.

## Inference scaling and competitive claims

Evaluate 1, 2, 4 and 8 views as a quality/latency curve. Fit feature transformations,
feature selection and calibration using context rows only, respecting nested folds
for calibration. Undo class permutations before averaging probabilities. Keep
regression quantiles ordered and report pinball loss and interval coverage; averaging
quantiles is not automatically a calibrated mixture distribution. Preserve query
order/chunk invariance under the declared tolerance and test with poisoned query labels.

Ensembling has no additional pretraining cost but consumes inference compute and
may hurt quality. A finite permutation ensemble does not guarantee exact invariance
or remove all position bias. The report's ≥2% improvement and calibration-error
threshold are hypotheses, not unit-test guarantees. No real-data test-time weight
updates are proposed under the synthetic-only rule.

The first defensible competitive claim is a measured quality/cost/latency tradeoff
against pinned simple, linear and tree baselines on declared common tasks. Comparing
with pinned open-source foundation models requires actual results under the same
protocol, not architectural similarity, synthetic histogram matching, FLOP estimates
or a borrowed leaderboard. Report paired per-dataset outcomes and uncertainty;
“matches TabICLv2” remains `NOT_MEASURED` until supported by such results.

## Correct the budget before spending

The $1,000 ceiling is aggregate planning capacity, not spend authorization. Keep a
ledger of preparation, filtering, GPU allocation including warmup/compile, concurrent
CPU/RAM, storage duration, transfer, checkpoints, inference and retries. Avoid counting
CPU included in a machine price twice. Free local work is zero incremental cloud spend,
not zero resource use. Distinguish estimated, observed and settled charges.

The report's five buckets × 20 minutes require **100 minutes** before startup,
compilation, verification or shutdown: not 1.5 hours. Its displayed rates give
`(2.69 + 64 × 0.06) × 100 / 60 = $10.88` for that interval alone; those prices are
report inputs, not verified current quotes. The displayed budget lines total $999.82,
so rounding does not provide operational margin. Reprice the soak and every stage
from actual packet settings and reserves before selecting an option.

Do not infer affordability from ≥15% MFU at 1,024 × 64. Use measured seconds and
cost per episode across the full curriculum, include padding/recomputation in the
compute accounting, and specify the FLOP convention behind any MFU number. The
15%/11% thresholds are report scenario breakpoints, not universal admission rules.
A 30% scenario freeing money does not automatically fund a second complete run.

Keep approximately $180 unallocated initially, then choose stage caps whose sum plus
reserve stays ≤$1,000. Budget expansion by “line + 10%” must debit that same reserve;
it cannot raise the aggregate cap. Count all attempted runs. Never automatically
restart, expand a segment, change providers or spend a favorable forecast surplus.

Use measured conservative generation and read rates with
`scripts/plan_production_supply.py` and the existing delivery guide. Full upfront
finite segments and a checkpoint-aware rolling executor are implemented; sustained
rolling throughput on the target host remains unmeasured.
Do not rent a GPU during CPU-only preparation. Prepared replay and compact stores
coexist during export, so budget combined peak occupancy and retention, not just
training-array bytes. Empty storage or exhausted prepared inventory stops consumption.

Before a main segment, predeclare numerical-failure, persistent-input-wait,
checkpoint-failure, projected-cap and validation-stagnation stop rules. Choose
thresholds from pilot variability; the report's 10% wait/15-minute and 10%-of-run
stagnation rules are candidates. Keep data-wait fraction distinct from actual GPU
utilization. Require atomic checkpoint/data acknowledgement and demonstrated recovery;
CPU deterministic recovery does not prove bit-identical CUDA recovery.

## U1–U10 disposition

| Report ticket | Actionable disposition |
| --- | --- |
| U1 | Profile and optimize repeated metadata work while preserving validation and identities; retain before/after evidence. No automatic 1% audit switch. |
| U2 | Use explicit versioned production domains and budgets; retain family-specific limits and historical refusals. |
| U3 | Measure existing lossless compact transport first. BF16 shards are a separate optional numerical experiment. |
| U4 | Establish held-out synthetic diagnostics, then ablate filters, learnable tails, rank laws and bounded reuse. |
| U5 | Verify existing batching/SDPA/BF16; profile remaining packing, full-block memory and compilation opportunities on exact candidates. |
| U6 | Test interruption and durable checkpoint/cursor recovery with actual intended state; measure checkpoint overhead. |
| U7 | Freeze context-only ensembles/calibration and report measured quality versus inference cost. No real-data fine-tuning. |
| U8 | Separate owner-approved benchmark protocol and provisioned assets; no protected-file edits or downloads. |
| U9 | Correct soak duration/cost, qualify actual shapes/batches and record hardware evidence through the guarded workflow. |
| U10 | Select finite training segments only after supply, recovery, quality and total-cost gates; cap all attempts cumulatively. |

This document adds a research plan only. Target A100 throughput, paid cost, final
quality and competitive parity remain `NOT_MEASURED`; no proposed U-ticket command
is presented as an implemented interface.
