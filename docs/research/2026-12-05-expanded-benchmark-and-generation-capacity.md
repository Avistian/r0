# Expanded benchmark proposal and current generation capacity

Date: 2026-12-05. Benchmark sizes below are planning targets, not statistical-power guarantees or an accepted replacement for #25. No data downloads, model training or paid execution are authorized by this document.

## Two different dataset counts

A real benchmark dataset is an independently sourced evaluation problem. A synthetic dataset is one sampled training task from a generator. Generating millions of tasks does not create millions of independent real-world validation domains. Different seeds, splits and context draws on one benchmark do not increase its independent source count.

## Proposed benchmark tiers

| Tier | Dataset target | Purpose |
| --- | ---: | --- |
| Fast development | 12–18 | Low-cost debugging and candidate screening; 4–6 per task type |
| Broad development | 45–60, including the fast tier | Shortlist comparison; 15–20 per task type |
| Final confirmation | 30–45 additional | Frozen selection evaluation; 10–15 per task type |

Thus the proposal needs approximately **75–105 distinct datasets**, not 87–123: fast development is a subset of broad development. Counts refer to datasets; report independent source-family counts separately because related datasets may share provenance. These ranges are r0 planning recommendations, not paper-prescribed requirements. Pilot cost and variance determine the feasible count and precision before execution.

Stratify by regression/binary/multiclass, context size, feature count, numeric/categorical/mixed types, missingness, class imbalance/cardinality, target noise and relevant subgroup structure. Do not try to populate every Cartesian combination equally: publish strata and their sampling rationale. Freeze inclusion criteria before outcomes and retain hard cases, unsupported cases and failures.

Keep derivatives, overlapping records and variants of the same original collection in one partition. Audit aliases, source lineage, hashes where permitted and benchmark/pretraining exposure; unresolved exposure is UNKNOWN, not proof of novelty. Public data is not secret: record project access and selection influence. Final confirmation is not used for prior/architecture/checkpoint tuning; once exposed, it cannot be claimed fresh again.

Maintain independent synthetic challenges alongside the real benchmark. Tag familiar mechanisms, unseen combinations and unseen mechanisms against the actual consumed training mixture. Report synthetic and real results separately. Author challenges independently of production generator code and keep latent mechanisms out of learner inputs.

## Candidate manifest and acceptance

Before acquiring assets, produce one row per candidate with stable dataset/source-family ID, URL/version, task/target, license/redistribution terms, row/feature/class counts, feature types, missingness and imbalance where documented, exclusions, known overlap/exposure, proposed tier/stratum, split rule and estimated evaluation cost. Record unknown fields explicitly. Documentation-derived estimates must be distinguished from measured asset statistics.

Deduplicate and review the manifest, confirm provisioning/access and exact hashes, then prepare a new protocol identity for human acceptance. Preserve the existing six-dataset protocol and protected files. Pin baseline package/weights, inference/tuning budgets, preprocessing, context/query IDs, metrics, aggregation and failure handling. TabPFN remains descriptive-only and cannot select/filter r0 models or tasks.

Use the fast tier for exploratory screening; broad development for a bounded shortlist; final confirmation only after selection freeze. Track all attempts and selection decisions. Estimate training-seed and dataset requirements from pilot variation and the intended practical effect/precision, preserving pairing and dataset-family dependence. Context draws and training seeds are separate variability axes, not extra independent datasets. A 75–105-dataset collection still does not guarantee representativeness or adequate power.

Owners: #36 comparison and proposed manifest; #34 identity/admission records; #37 resource/precision decision; #38 final claim limits. An expanded protocol is a separate reviewed proposal, not a silent edit to closed #25.

## Current generator: code limits, not capacity promises

Checked current working-tree source:

- `RunRequest` accepts **1 to 100,000,000 requested tasks per run**, with `group_size` 1–1,024. This is input validation, not proof that such a run finishes.
- Seeds and task addresses are nonnegative integers below `2**63`; the requested interval must fit. Separate intervals/runs allow further requests. This address space is not a count of unique useful distributions: identical controls, replay, finite precision and duplicate mechanisms can produce repetition.
- `run_generation` accepts 1–16 workers. Worker scaling, sustained throughput and whole-catalog success rates have not been established by the tiny probe below.
- The explorer creates **one task per Generate/Next action**. Bulk saved generation and `OnlineDatasetStream` use the shared library; preview count is not total generator capacity.
- Family API defaults: 120 seconds and 256 MiB output budget. Explorer request execution defaults: 60 seconds and 256 MiB output budget. Explicit caller controls can differ. `max_bytes` is a saved-output budget, not an OS RAM limit. Causal construction has separate admission estimates/limits.
- The generation coordinator's `max_seconds` is an admission deadline checked between tasks, not a hard process kill timer. Hard runtime enforcement requires the appropriate worker/watchdog path; do not infer it from that field alone.
- The component registry contains editable starting assemblies and supports other compatible compositions. Registry length is neither the number of possible generated datasets nor full paper coverage.

Source pointers: `src/r0/modules/generation/lib/requests.py`, `runs.py`, `dataset_family.py`; `src/r0/modules/explorer/lib/training_sampler.py`.

## Practical capacity measurement

The local probe uses 10 requested tasks for each of three selected families, regression, 64 rows × 8 features, seed 20261205, one generation worker, one numerical thread, 20-second admission budget and 16-MiB saved-output budget per family. It times generation plus archive/receipt writes, excludes initial imports and excludes graph rendering/model training. Reloaded archives establish saved-task count. It is a single small batch per family, not a steady-state throughput benchmark or representative distribution survey.

Raw script, complete run artifacts and results: `outputs/capacity-probe-2026-12-05/`. Results are appended after completion. Shapes and task semantics are deliberately small; rates must not be extrapolated to full I2, fitted trees, large tables or arbitrary compositions. Previous broad graph draws have hit local resource limits; failures must remain counted.

For an eventual measured mixture, forecast retained task count using both the measured end-to-end accepted-task rate and bytes per retained task under representative workloads: approximately `min(time_budget * retained_rate, output_budget / retained_bytes_per_task)`. Include rejects, metadata, caching, storage reserves, generation/training contention and uncertainty. Streaming removes full-corpus retention but still needs bounded buffers/checkpoints and sufficient generation throughput. No million-task/day or full-disk capacity claim follows from a ten-task probe.

## Research basis

The staged comparison and statistical boundaries follow the [primary-source research note](2026-12-05-prior-comparison-primary-sources.md) and [issue #36](https://github.com/Avistian/r0/issues/36). The proposed dataset counts and tier structure are project recommendations; they are not reported experimental results.

## Observed local probe results

| Family | Saved/requested | Wall seconds | Saved datasets/second | Total output bytes |
| --- | ---: | ---: | ---: | ---: |
| analytic/linear | 10/10 | 0.473 | 21.15 | 81,037 |
| graph/lin | 10/10 | 18.815 | 0.53 | 4,098,333 |
| network/dense | 10/10 | 0.720 | 13.89 | 204,538 |

All 30 requests completed with zero recorded failures; each reloaded table had shape 64 × 8. The live registry returned 48 starting assemblies. Environment: Linux-6.6.87.2-microsoft-standard-WSL2-aarch64-with-glibc2.39; numerical threads: 1. No sustained-rate, all-family success, training throughput or predictive-quality claim is made.


For the subsequent 180-task measurement and explicitly conditional time/storage
estimates, see [current dataset capacity](2026-12-05-current-dataset-capacity.md).
