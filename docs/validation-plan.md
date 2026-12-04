# Validation plan: checking the priors and the model

This is the full design behind the short [validation plan in the README](../README.md#validation-plan-checking-the-priors-and-the-model). It is a design. Nothing in it has been run, and no number in it is a measured result. A rule marked **†** is a starting guess that the owner must set and freeze before the first run.

Experiment cards: [V0–V9, the priors and the pilot](validation-priors.md) and [V10–V19, the learner and the model](validation-model.md).

## Ground rules

- **Verdicts.** Every experiment ends in one of `PASS`, `FAIL`, `INCONCLUSIVE` (the interval
  crosses the margin), `INVALID` (a control failed, so the result says nothing about the
  prior) or `NOT_MEASURED`. A missing check is `UNVERIFIED`, never a pass.
- **Freeze first.** Seeds, task lists, learners, margins and report code are fixed and
  hashed before any run. A changed margin or source is a new protocol version. Confirmatory
  runs use fresh seeds (namespace starting at 2,800,000, as in the
  usefulness-gate design, `docs/generator-usefulness-final-check.md` — *planned: this
  file is on branch `docs/generator-usefulness-gate`, not on `main`*). Seeds used while
  developing a generator are never reused for confirmation.
- **No cherry-picking.** Rejected, failed and pending tasks stay in the denominators. No
  rerolling until a task looks good. Bootstrap over whole tasks and datasets, never over rows.
- **Real data stays out of training.** Real tables are used only to measure and compare,
  never to pick generator settings or filter tasks. Coverage experiments use a development
  pool that excludes the milestone datasets in the
  [evaluation protocol](specs/0025-evaluation-protocol.md).
- **TabPFN is a yardstick only.** Its outputs never serve as targets, filters or
  distillation signals ([AGENTS.md](../AGENTS.md)). TabPFN v2's prior generator is not open source, so
  TabPFN v2 is compared through its predictions, never through its prior.
- **Compute.** Experiments marked CPU run locally and cost no cloud money. Paid Modal runs
  start only through the guarded lane in [ADR 0004](adr/0004-guarded-agent-compute-lane.md),
  after the owner approves the budget. Agents do not call Modal.
- **Evidence.** Raw logs stay in the ignored `docs/evidence/` folder. Each PR also checks
  in a small summary file under `docs/verification/` (planned; verdict, seeds, hashes,
  denominators) so a reviewer can open it.

## Tooling these experiments use

The experiments reuse existing code and three planned tools. They are not repeated here.

| Tool | Status | Used by |
| --- | --- | --- |
| Predictive oracles: exact GP, beta–Bernoulli, Dirichlet–categorical ([cards](../tests/fixtures/oracles/README.md), [spec](specs/0022-oracles.md)) | on `main` | V10 |
| Generator diagnostics and coverage ([spec](specs/0023-generator-diagnostics.md), [`configs/diagnostics/coverage.toml`](../configs/diagnostics/coverage.toml)) | on `main` | V3, V7 |
| Diversity audit ([`scripts/report_diversity.py`](../scripts/report_diversity.py)) | on `main` | V7 |
| Independent synthetic challenges ([spec](specs/0024-challenges.md)) | on `main` | V11 |
| Offline comparison runner and frozen baselines ([spec](specs/0026-offline-comparison.md), `src/r0/modules/comparison`) | on `main` | V18 |
| Evaluation protocol and development/milestone datasets ([spec](specs/0025-evaluation-protocol.md)) | on `main`, human freeze pending | V6, V18, V19 |
| Gates 1–4 usefulness design (`docs/generator-usefulness-final-check.md`, on branch `docs/generator-usefulness-gate`) | *planned* (side branch `docs/generator-usefulness-gate`) | V2, V4, V5, V7, V16, V17 |
| Context learning-curve probe `probe_learning_curve` | *planned* (not on `main`; exists on branch `feat/context-learning-curves`) | V4, V5, V8 |
| Law contracts: authored files under `docs/contracts/laws/` plus a fixed-seed large-sample test | *planned* (brief 01) | V1 |
| Checked-in summaries under `docs/verification/`, `scripts/write_verification_summary.py` and `.github/PULL_REQUEST_TEMPLATE.md` | *planned* (brief 02) | all |
| Seed atlas and drift diff (`scripts/build_seed_atlas.py`) | *planned* (brief 03) | V3 |
| Model, training loop and evaluation module (`src/r0/modules/{model,training,evaluation}/lib`) | *planned*, empty today | V10–V19 |

## Stages

Each stage has an exit rule. Do not start the next stage until the current one is
`PASS`, or the owner records why a `FAIL` or `INCONCLUSIVE` is accepted.

| Stage | Experiments | Needs a learner | Where it runs | Exit rule |
| --- | --- | --- | --- | --- |
| 0. Freeze | V0 | no | review | Threshold register filled and hashed |
| 1. Generator correctness | V1–V3 | no | CPU | Every enabled law and profile has a witness or is listed `UNVERIFIED` |
| 2. Task quality | V4–V8 | no | CPU | V4 controls valid; V5–V8 results read and recorded |
| 3. Prior pilot | V9 | external harness | Modal | Decision rule applied; one prior mixture chosen to carry forward |
| 4. Learner correctness | V10–V11 | yes (tiny) | CPU, small GPU | Exact-answer and invariance checks pass |
| 5. Training behaviour | V12–V15 | yes | Modal | Noise floor measured; loss and calibration behave |
| 6. Decisive comparisons | V16–V19 | yes | Modal and CPU | Paired result and real-benchmark result reported, claims bounded |

| ID | Experiment | Stage | Cost |
| --- | --- | --- | --- |
| [V0](validation-priors.md#v0-freeze-the-protocol-and-the-threshold-register) | Freeze protocol and threshold register | 0 | none |
| [V1](validation-priors.md#v1-per-law-distribution-contracts) | Per-law distribution contracts | 1 | CPU |
| [V2](validation-priors.md#v2-construction-witnesses-and-delivery-gate-1) | Construction witnesses and delivery | 1 | CPU |
| [V3](validation-priors.md#v3-seed-atlas-and-drift-diff) | Seed atlas and drift diff | 1 | CPU |
| [V4](validation-priors.md#v4-probe-control-validity-gate-2-part-1) | Probe control validity | 2 | CPU |
| [V5](validation-priors.md#v5-learnability-screen-gate-2-part-2) | Learnability screen | 2 | CPU |
| [V6](validation-priors.md#v6-real-table-coverage) | Real-table coverage | 2 | CPU |
| [V7](validation-priors.md#v7-diversity-duplicates-and-collapse-gate-3) | Diversity, duplicates and collapse | 2 | CPU |
| [V8](validation-priors.md#v8-reference-comparison-with-the-tabicl-prior) | Reference comparison with the TabICL prior | 2 | CPU |
| [V9](validation-priors.md#v9-prior-ablation-pilot-a0a6) | Prior ablation pilot A0–A6 | 3 | Modal, $20–39 (prior build spec) |
| [V10](validation-model.md#v10-exact-answer-checks) | Exact-answer checks | 4 | CPU, under $1 (R0 estimate) |
| [V11](validation-model.md#v11-invariance-isolation-and-challenges) | Invariance, isolation and challenges | 4 | CPU |
| [V12](validation-model.md#v12-in-prior-held-out-loss) | In-prior held-out loss | 5 | included in every run |
| [V13](validation-model.md#v13-seed-noise-floor) | Seed noise floor | 5 | one extra run per prior, unknown until T20 timings |
| [V14](validation-model.md#v14-scaling) | Scaling | 5 | about 5.6× the largest run (see V14) |
| [V15](validation-model.md#v15-in-prior-calibration) | In-prior calibration | 5 | included in every run |
| [V16](validation-model.md#v16-paired-prior-ablation-gate-4) | Paired prior ablation | 6 | unknown; see V16 |
| [V17](validation-model.md#v17-cross-prior-matrix) | Cross-prior matrix | 6 | unknown; see V17 |
| [V18](validation-model.md#v18-real-benchmark-against-baselines-and-tabpfn-v2) | Real benchmark against baselines and TabPFN v2 | 6 | CPU, unknown |
| [V19](validation-model.md#v19-real-data-calibration-and-uncertainty) | Real-data calibration and uncertainty | 6 | included in V18 |

## Reading the results

| Pattern | What it means | Next step |
| --- | --- | --- |
| V1 or V2 fails | A generator does not do what its spec says | Fix the generator; nothing later is meaningful |
| V4 `INVALID` | The probes cannot separate easy, nonlinear and noise tasks | Fix controls before reading V5 |
| V5 weak but V6 passes | Tasks resemble real tables but are easy or noisy | Revisit difficulty and noise settings |
| V6 uncovered tables | The prior misses a region real tables occupy | Add the missing mechanism; do not tune to those tables |
| V10 fails | Training loop, mask or loss bug | Fix before any scaling run |
| V12 good, V18 poor | Learner is fine; prior and real data disagree | V6, V8, V17 |
| V12 poor | Model or training problem | V10, V13, V14 |
| V14 flat early | Model or prior is the bottleneck | Change one, then repeat V16 |
| V16 `INCONCLUSIVE` | Effect is within noise | More seeds or tasks, then report; do not rerun until it passes |

## Threshold register (starting guesses)

Every threshold marked † above is a starting guess, not a value taken from a paper or from
earlier results. The owner sets and freezes each one in V0.

| Where | Threshold | Starting guess |
| --- | --- | --- |
| [V1](validation-priors.md#v1-per-law-distribution-contracts) | KS p-value; moment tolerance; mutation size | 0.001; 4 standard errors; 5% |
| [V3](validation-priors.md#v3-seed-atlas-and-drift-diff) | atlas seeds per profile; drift flag | 50; 3 bootstrap standard errors |
| V4–V5 | practical margin | 0.02 bounded-loss units (from the usefulness-gate design, itself an r0 choice) |
| [V6](validation-priors.md#v6-real-table-coverage) | coverage; per-feature range | 90%; 95% |
| [V7](validation-priors.md#v7-diversity-duplicates-and-collapse-gate-3) | near-duplicates; effective clusters; share deviation | 1%; 50% of k; 0.02 |
| [V8](validation-priors.md#v8-reference-comparison-with-the-tabicl-prior) | share of TabICL tasks covered | 90% |
| [V10](validation-model.md#v10-exact-answer-checks) | NLL gap; mean error; coverage band; total variation | 0.02 nats; 0.05 sd; 0.88–0.92; 0.02 |
| [V11](validation-model.md#v11-invariance-isolation-and-challenges) | exact tolerance; approximate: p95 change, mean log-loss change | 1e-4; 0.02, 0.005 |
| [V12](validation-model.md#v12-in-prior-held-out-loss) | seen–unseen gap | 5% |
| [V14](validation-model.md#v14-scaling) | last-doubling improvement | 1% |
| [V15](validation-model.md#v15-in-prior-calibration) | ECE; interval coverage error | 0.02; 0.03 |
| [V16](validation-model.md#v16-paired-prior-ablation-gate-4) | practical margin; subgroup tolerance; paired seeds | 1% relative loss; 0.5%; 5 |
| [V18](validation-model.md#v18-real-benchmark-against-baselines-and-tabpfn-v2) | closeness to TabPFN v2 | none today; owner decides |
| [V19](validation-model.md#v19-real-data-calibration-and-uncertainty) | ECE excess; coverage error | 0.01; 0.05 |

Costs above come from the project's prior build spec and research notes, which live
outside this repo (R0 under $1, R1 runs $5–40, the A0–A6 pilot $20–39). The sums for V13, V14, V16 and V17 multiply those ranges and
are estimates, not measurements; the Modal timing smoke test (T20) replaces them.
Generator-side checks (V1–V8) cost no cloud money.

