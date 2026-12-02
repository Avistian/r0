# Validation experiments V0–V9: freeze, generator checks, task quality and the prior pilot

Part of the [validation plan](validation-plan.md) (ground rules, tooling, stages, threshold register). Rules marked **†** are starting guesses for the owner to set. Experiments for the learner and the model are in [validation-model.md](validation-model.md).

## Stage 0: freeze

### V0. Freeze the protocol and the threshold register

- **Question:** what do `PASS` and `FAIL` mean, before anyone sees a number?
- **Setup:** one table listing every threshold marked **†** below, with the value, who set it
  and the date. Hash it with the generator source, the seed namespace and the task lists.
  Finish the draft ADRs that the experiments rest on:
  [0003](adr/0003-evaluation-protocol-v0-is-frozen.md),
  [0008](adr/0008-model-scope-v0.md),
  [0011](adr/0011-tabpfn-v2-is-the-reference-never-a-teacher.md),
  [0012](adr/0012-prior-mixture-single-table-core-first.md). ADR 0003 is protected;
  the owner edits it, not an agent.
- **Pass/fail:** the register exists and is hashed. Without it, results are `NOT_MEASURED`.
- **Cost:** none. **Depends on:** nothing. **Order:** first.

## Stage 1: generator correctness (no learner)

### V1. Per-law distribution contracts

- **Question:** does each sampled scalar, weight and noise law follow the distribution its
  spec says, rather than just match a second copy of the same code?
- **Setup:** for each law, write the expected distribution from the paper or the spec:
  family, parameters, mean, variance, support and a few quantiles. Draw 20,000 samples at
  fixed seeds and compare. Use a Kolmogorov–Smirnov test for continuous laws and a
  chi-square test for discrete ones. Run three seed namespaces. Laws with no closed form
  (truncations, mixtures, laws the source leaves undisclosed) are tested against an
  independent re-implementation and labelled `WIRING ONLY`. That label is not a
  correctness claim. Start with the Beta and Gamma laws.
- **Metric:** test p-value, and sample mean and variance against the exact values in units
  of standard error.
- **Pass/fail:** `PASS` if all three seed namespaces give p ≥ 0.001† and moments within
  4 standard errors. `FAIL` if any law is rejected. Mutation control: a copy of the law
  with one parameter shifted by 5%† must be rejected by the same test; if not, the test
  is too weak, so raise the sample count or switch to a moment test and mark the result
  `INVALID` until it catches the mutation.
- **Cost:** CPU, seconds per law. **Depends on:** brief 01 (law contracts), spec of each
  law. **Order:** first run in stage 1.

### V2. Construction witnesses and delivery (Gate 1)

- **Question:** does every profile in the candidate mixture have an independent
  calculation that checks its construction, and do saved, replayed and online tasks agree?
- **Setup:** follow Gate 1 of the usefulness-gate design. List every enabled profile. For
  each, attach a worked independent witness (a hand calculation or a reviewed reference)
  that covers the compositions the profile uses. Run `make check` and the changed-path tests
  on the final code. Check reload and replay equality, online equality, resume from an
  acknowledged prefix, schemas and class vocabularies, context/query separation and
  refusals.
- **Metric:** count of profiles by status: `implemented-verified`,
  `implemented-unverified`, `missing`, `source-undisclosed`.
- **Pass/fail:** `PASS` if every enabled profile is `implemented-verified` and no
  mismatch, silent retry or leaked query label appears. A profile with no witness is
  `UNVERIFIED`, not passing. Any unexplained mismatch is `FAIL`.
- **Cost:** CPU. **Depends on:** V1 for the laws a profile uses. **Order:** after V1.

### V3. Seed atlas and drift diff

- **Question:** what does each profile produce, and did this change alter it?
- **Setup:** for 50† fixed seeds per profile, generate tasks and store summary statistics
  (rows, features, categorical share, class balance, target skew, correlation summary,
  missingness) with histograms. Save a hash of every task. For each PR, regenerate the atlas
  and diff it against `main`.
- **Metric:** task hashes; summary statistics per profile.
- **Pass/fail:** a PR that claims no behaviour change must give identical hashes for all
  atlas seeds, otherwise `FAIL`. A PR that claims a change must list the affected profiles,
  and the diff must be confined to them. Within a changed profile, flag any summary
  statistic that moves by more than 3† bootstrap standard errors for human review.
- **Cost:** CPU, minutes per PR. **Depends on:** brief 03 (seed atlas). **Order:** after V1,
  repeated on every generator PR.

## Stage 2: task quality (no learner)

### V4. Probe control validity (Gate 2, part 1)

- **Question:** can the cheap probes (constant, linear, forest) tell easy, nonlinear and
  pure-noise tasks apart? If not, V5 means nothing.
- **Setup:** per task type (regression, binary, multiclass), generate analytic controls
  with rules written independently of the generators: easy (noiseless affine or linearly
  separable), nonlinear (interaction or XOR), noise (labels independent of features). Use
  100 fresh tasks per cell, seeds from 2,910,000, 256 rows with 192 context and 64 query.
  Probe with `probe_learning_curve` (planned, see the tooling table) at context sizes 8, 32 and 128, three repeats, fixed
  learners. Bootstrap whole tasks, 2,000 resamples, 95% intervals.
- **Metric:** bounded-loss improvement over the constant predictor, per learner.
- **Pass/fail:** at 128 examples, the easy control's linear gain and the nonlinear
  control's forest-over-linear gain have lower bounds above 0.02†. For noise, every
  learner's gain has an upper bound no greater than 0.02†. Otherwise `INVALID`. The first
  control run (12 tasks per cell) was `INVALID` for binary noise; this larger fixed
  follow-up runs once, and its result is kept whether it passes or not.
- **Cost:** CPU. **Depends on:** V0. **Order:** before V5.

### V5. Learnability screen (Gate 2, part 2)

- **Question:** are the generated tasks learnable but not trivial?
- **Setup:** 12 tasks per enabled family × task-type cell at fixed settings, same probes,
  same intervals as V4. Compare with the V4 easy controls.
- **Metric:** per cell: gain over constant, gain from 8 to 128 context rows, forest-versus-
  linear gap.
- **Pass/fail:** classify each cell as in Gate 2: `learnable signal observed`,
  `nontrivial evidence observed` (excess over easy controls with lower bound above 0.02†),
  `easy under these probes`, or `unresolved`. The candidate is `NEEDS_WORK` if no cell shows
  nontrivial learnability. No global "percent useful" number is reported. This is a
  probe-relative reading, not a proof of training benefit.
- **Cost:** CPU. **Depends on:** V4 valid. **Order:** after V4.

### V6. Real-table coverage

- **Question:** do real tables fall inside the range of tables the prior produces?
- **Setup:** the owner provides a development pool of real tables (OpenML or TabArena
  style), outside Git, that excludes the milestone datasets of the evaluation protocol.
  Keep tables inside the prior's size limits and list the rest as out of scope with counts.
  Compute meta-features for each real table and for 5,000† prior tasks per task type at
  matched limits: rows, features, categorical share, missing share, class count and
  imbalance entropy, target skew and kurtosis, mean absolute feature correlation, the
  number of principal components covering 90% of variance, and landmarkers (1-nearest
  neighbour, decision stump, logistic-regression accuracy or R²). Transform each
  meta-feature to quantile ranks. A real table is **covered** if its distance to the
  nearest prior task is at most the 95th percentile of leave-one-out nearest-neighbour
  distances among prior tasks. Also report, per meta-feature, whether the real value lies
  inside the 1st–99th percentile of the prior.
- **Metric:** share of real tables covered, per task type; list of uncovered tables with
  the meta-features that put them outside.
- **Pass/fail:** `PASS` if at least 90%† of real tables are covered in every task type and
  at least 95%† fall inside every single meta-feature range. Uncovered tables are named,
  not dropped. The reverse view (share of prior tasks far from every real table) is
  reported without a pass/fail rule, because a good prior should be broader than a small
  real pool. This is diagnostic only: the result must not be used to tune the prior toward
  particular real tables.
- **Cost:** CPU. **Depends on:** V0, V3 for the prior sample, owner-provided data.
  **Order:** after V5.

### V7. Diversity, duplicates and collapse (Gate 3)

- **Question:** are the generated tasks different from each other, and do the realized
  family shares match the requested mixture?
- **Setup:** 10,000† tasks from the frozen mixture. Check exact duplicates by hash.
  Measure near-duplicates (meta-feature distance below a small radius and agreeing
  predictions on a shared query set). Cluster meta-features with k-means, k = 50†, and
  compute the effective number of clusters, exp(entropy of cluster shares). Compare
  requested and realized family shares, including rejections, and report class balance,
  missingness, categorical share and rejection rate per family. Reuse
  `scripts/report_diversity.py` where it applies.
- **Metric:** duplicate count, near-duplicate share, effective clusters, share deviation.
- **Pass/fail:** `PASS` if exact duplicates = 0, near-duplicate share ≤ 1%†, effective
  clusters ≥ 50%† of k, and no family's realized share differs from the requested share by
  more than 0.02† absolute after accounting for rejections. Zero eligible agreement pairs
  is `NOT_MEASURED`, not perfect diversity.
- **Cost:** CPU. **Depends on:** V3. **Order:** parallel with V6.

### V8. Reference comparison with the TabICL prior

- **Question:** is there a region of tables a published open prior produces that r0's prior
  does not?
- **Setup:** in a separate environment, outside `src/`, install `tabicl` and sample its
  `mix_scm` prior (its prior code is public; TabPFN v2's is not). Match limits to r0's
  (rows, features, classes). Compute the V6 meta-features for both samples. Run the V5
  probes on both. This is comparison only; samples are never added to r0 training data.
  The owner provides the environment, since agents do not download packages.
- **Metric:** share of TabICL tasks covered by r0 (the V6 rule, with TabICL tasks in place of
  real tables); two-sample classifier AUC (gradient boosting, 5-fold) between the two meta-
  feature clouds; probe-gain distributions side by side.
- **Pass/fail:** `PASS` if at least 90%† of TabICL tasks are covered by r0. The classifier
  AUC is reported with no pass/fail threshold, because the two priors are meant to differ.
  Regions that TabICL covers and r0 misses are listed as work items.
- **Cost:** CPU. **Depends on:** V6, V5, owner-provided environment. **Order:** after V6.
  *Unverified: exact `tabicl` version and its default settings; pin them in the frozen
  protocol.*

## Stage 3: prior pilot on an external harness

### V9. Prior ablation pilot A0–A6

- **Question:** which prior design choices help at small scale, before r0's own learner
  exists?
- **Setup:** arms A0–A6 from the project's prior build spec (a planning document outside this repo) (A0 default, A1 extra function families, A2
  all-graph SCM, A3 50% trees, A4 node noise, A5 no missingness, A6 TabICLv2 as trained).
  Pre-generate the same number of tables per arm. Fix steps and tables, never wall time,
  because slow generators would otherwise get less data and lose for the wrong reason. Train
  with an external harness (TFM-Playground / nanoTabPFN) on Modal and score on the
  development tracks. Run A0 twice to measure noise.
- **Metric:** dev-track ROC-AUC (classification) and the frozen regression metric; mean gain
  over A0, A0 seed-to-seed difference, share of tasks where the arm wins.
- **Pass/fail:** an arm beats A0 only if its mean gain exceeds twice the A0 seed-to-seed
  difference and holds on at least two thirds of tasks (rule from the prior build spec); otherwise keep the
  simpler option. With two A0 runs the noise estimate is thin, so treat a win as a lead for
  V16, not a conclusion.
- **Cost:** $20–39 from the prior build spec (five arms, one seed ≈ $20; seven arms, two seeds ≈ $39).
  **Depends on:** V1–V8 at least `INCONCLUSIVE` with no `FAIL`; owner approval of the
  budget; the harness is outside r0's code (state this in ADR 0006 before use). **Order:**
  after stage 2.

