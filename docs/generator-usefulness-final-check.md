# Final generator readiness and usefulness check

This protocol separates a usable generator from evidence that its data improves
training. It completes the generator-side decision for #28–#30; actual learner
training and downstream claims remain owned by #33/#36. No training/cloud run is
authorized by this document. The checked-in plan is a **design**, not a fabricated
PASS receipt.

## Freeze one candidate and preserve the comparator

Before confirmation, save immutable hashes of:

- generator source, dependencies, selected public requests and mixture weights;
- paper/option coverage: implemented-verified, implemented-unverified, missing,
  or source-undisclosed, with exact component scope and runnable configuration;
- a reference using the existing TabICL-shaped source mixture, explicitly qualified
  as the r0 implementation rather than an exact peer checkpoint reproduction;
- resource limits, candidate-ID ranges, split rules, probe settings and report code.

The reference configuration starts from `configs/generation/tabicl-source-mix-cpu.json`;
its tiny demonstration dimensions must be replaced with explicitly recorded common
dimensions before comparison. Do not silently change its source mixture or retry
policy. Any amended request, threshold or source creates a new protocol version.

The existing 1,000-task corpus, 100-task curve sample and GP length-scale study are
**development evidence**: they already informed choices and cannot become the
confirmatory set. Use a fresh seed namespace beginning at 2,800,000, reserving
disjoint candidate/reference/control ranges in the frozen manifest. All selected
IDs appear before generation, including IDs that later fail or remain pending.

## Gate 1: construction and delivery

For every profile enabled in the candidate mixture, require a scoped independent
numerical witness or a reviewed reference comparison for its declared construction.
A profile's proof must cover its used compositions; a primitive test alone does
not certify a new combined pipeline. Preserve source-specific adaptations and
unknown paper details instead of assigning them invented values.

Run the fast check and changed-path tests on the final runtime. Reuse an exhaustive
result only when the checked runtime is provably identical; record the exact
source comparison. Check saved reload/replay, online equality, acknowledged-prefix
resume, schemas/class vocabularies, context/query separation, numerical refusals
and bounded failure custody. A missing proof is `UNVERIFIED`, not a passing count.

Any unexplained mismatch, silent retry, leaked query label, incorrect failure
denominator or invalid task marked accepted makes this gate `FAIL`. A legitimate
declared resource/source refusal is retained and assessed against the frozen
acceptance-rate/cost budget; it is not automatically a numerical defect.

## Gate 2: learnable difficulty on fresh tasks (revised control-relative screen)

Start with 12 independently seeded tasks per enabled family × task-type cell.
Freeze dimensions/noise/settings within that cell in advance; report each regime
separately. Do not treat 12 heterogeneous profiles as 12 repeats of one profile.
Use 256 rows with 192 context rows and 64 query rows where supported. Unsupported
cells need explicit exclusions and counts; do not silently resize their tasks.

Add 12 tasks for each of three analytical controls per task type:

1. Easy: a noiseless affine rule / linearly separable categorical rule.
2. Learnable nonlinear: an interaction/XOR rule with an independently defined label rule.
3. Pure noise: labels generated independently of the features.

Call the public `probe_learning_curve` interface with training sizes 8/32/128,
64 held-out **context** rows, three nested repeats, and fixed constant/linear/forest
settings. Encoders and fits use training rows only. Query values, latent mechanisms
and privileged scores never enter this screen. The offline LightGBM/linear report
adds R² and genuine probability-based AUROC at the fixed 128/64 split. Never label
the bounded regression curve loss as R² or compute AUROC from class labels.

Collapse repeats within each independent task first. Compute paired improvements
over constant, 8→128 context gains, and stronger-versus-linear gaps on common
available folds. Bootstrap whole tasks, stratified by the frozen family/task-type
cell; never bootstrap rows or treat overlapping repeats as independent datasets.
Retain raw predictions, losses, absent-class cases, intervals and all denominators.

The initial diagnostic practical margin is **0.02 bounded-loss units**, an explicit
r0 screening choice, not a threshold disclosed by a paper. Use 95% task-bootstrap
intervals with 2,000 resamples and seed 2,800,099. Report unadjusted intervals as
exploratory across many cells; do not infer a catalogue-wide confidence guarantee.

Classify each cell as follows, without filtering individual tasks:

- **Learnable signal observed:** a learner's paired improvement over constant has
  a lower interval bound above 0.02. Retain the learner and actual gap.
- **Nontrivial evidence observed:** learnability is observed and either the context
  gain or stronger-versus-linear gap exceeds the corresponding easy-control
  quantity by more than 0.02 at its lower interval bound. Bootstrap candidate
  tasks and independent easy-control tasks separately within each replicate.
  Absolute gains alone are insufficient: easy tasks can benefit from more context
  and one baseline can outperform another even on a simple decision rule.
  This is probe-relative evidence, not intrinsic problem complexity.
- **Easy under these probes:** already-small-context performance approaches the
  larger-context performance and the independent easy-control distribution. For
  the predeclared linear learner, require the entire context-gain interval inside
  [-0.02, 0.02] and the entire interval for candidate-minus-easy-control loss at
  eight examples inside [-0.02, 0.02]. Bootstrap the independent control tasks
  separately within each replicate. This equivalence criterion may leave many
  cells unresolved; a nonsignificant difference is not evidence of equivalence.
- **Unresolved:** insufficient classes/tasks, unavailable fits, or intervals that
  do not establish the above. Failure of probes is not proof of pure noise.

The control suite must distinguish easy, nonlinear and noise behavior before
interpreting candidate cells. At 128 examples require the easy control's linear
improvement over constant and the nonlinear control's forest improvement over
linear to have lower bounds above 0.02. For noise, require each fixed learner's
improvement over constant to have an upper bound no greater than 0.02. Freeze
the actual analytical rules, distributions and all learner settings before this
check; do not tune controls until they pass on the confirmatory seeds. If a
control interval is inconclusive or a required metric unavailable, the screen is
`INVALID`, not a generator quality verdict. Compare candidate and reference by task type and
predeclared cell weights; do not pool unlike losses or select the best seeds.
No global "useful percentage" or automatic mixture acceptance is inferred from
these exploratory intervals. A candidate lacking any demonstrated nontrivial
learnability is `NEEDS_WORK`; unresolved cells remain visible in the next pilot.

## Gate 3: breadth, diversity and resource cost

Report proposed, source-accepted, valid-weak/flagged, transformed, rejected, failed,
pending, queued and actually consumed counts separately. Preserve the original
draw population and every optional selection probability. Valid rare, weak,
constant and saturated cases remain represented; no rerolling until a task looks good.

Measure requested versus realized regimes and structural summaries, class balance,
missingness, categorical share, observed duplication and eligible functional
agreement. Zero eligible agreement pairs mean `NOT_MEASURED`, not perfect diversity.
Compare at the same task budget and report any displaced families.

Charge generation, serialization, loading, probe fitting, waiting, memory and
storage separately. Record concurrency and host contention. Online delivery must
show bounded prefetch and deterministic resume; a diagnostic pilot need not run
on every training task. Production throughput needs measurement on the intended
training hardware. Local CPU examples do not qualify GPU/hosted/100M throughput.

## Gate 4: decisive training ablation, owned by #33/#36

Train reference-mixture and candidate-mixture models with the **same r0 learner**:
architecture, paired initialization seeds, optimizer, preprocessing, target head,
inference settings and evaluation tasks. Use at least five paired model seeds.
First compare equal numbers of consumed query targets, as #36 requires. Separately
compare equal end-to-end compute/wall budgets on the same hardware, charging
generation and precomputation to the relevant arm. Do not change the prior and
architecture together and attribute the result to data alone.

Freeze a development evaluation suite before fitting: fresh tasks from each named
regime, withheld mechanism/parameter combinations, and untouched source identities.
Protected milestone suites remain unchanged and unused for generator selection.
TabPFN outputs never supply targets, filters or adaptation signals.

Recommended primary losses are classification log loss divided by log(class count)
and regression squared error divided by training-context target variance with a
declared floor. Macro-average by dataset/regime within task type, then use frozen
task-type weights. Keep AUROC/R², per-family failures, calibration and tail losses
as separate secondary results. Freeze practical improvement and subgroup
non-regression margins with the model/evaluation protocol before any training;
the 0.02 probe-screen margin is **not** automatically a training-acceptance margin.

Use paired uncertainty by dataset and model seed. `PASS` requires a lower bound
above the frozen practical improvement margin and upper bounds below every frozen
critical-subgroup regression tolerance, with valid cost/consumption accounting.
A credible violation is `FAIL`; intervals crossing the margins are `INCONCLUSIVE`.
Report equal-example and equal-compute results separately. Broad claims require
held-out mechanisms and the additional architecture check required by #36.

## One final report, with bounded claims

The report names exact code/request/manifest hashes, includes every gate's outcome,
and links raw evidence. Generator-side readiness may be established while downstream
benefit remains `NOT_MEASURED`; these are separate fields, never one overloaded PASS.

Current known blockers to Gate 4 are the unfinished training runtime/selected learner,
frozen development evaluation, practical training margins and authorized execution
budget. These do not excuse missing generator implementation options. Missing
generator code stays in #28–#30 and receives its own implementation PR.

## Connection to published evaluation methods

[TabICL §5.3 and Figure 9](https://openreview.net/pdf/c8aab432ba86c6c4c025525580fc90720bc26d64.pdf#page=9)
compare pretraining with and without tree-based SCMs under the same stage-one
training setup, then measure performance across real datasets. This motivates
Gate 4's controlled generator ablation; it does not certify our implementation.

[MITRA](https://proceedings.nips.cc/paper_files/paper/2025/file/177d68f4adef163b7b123b5c5adb3c60-Paper-Conference.pdf)
separates individual-prior effectiveness, within-prior diversity/overfitting and
cross-prior distinctiveness. Once the learner and execution budget are available,
extend Gate 4 with a cross-prior matrix: train the same learner on each candidate
prior, evaluate fresh held-out tasks from every prior, and retain the diagonal
versus cross-prior losses alongside real-data generalization. A prior that only
creates unpredictable noise must not earn credit for high cross-prior loss.
These are training experiments, not substitutes for numerical generator checks.
They remain `NOT_MEASURED` until actually run.

Our constant/linear/tree context-learning-curve screen is an explicitly authored
lower-cost diagnostic. It neither reproduces MITRA's trained-TFM comparisons nor
proves foundation-model benefit. Visual galleries and marginal distributions can
reveal defects, but alone establish neither learnability nor useful difficulty.

For runnable diverse sampling, saved data and online consumption examples, see
[the practical guide](diverse-datasets-training.md) (delivery PR #214).

## Retained first control experiment and fixed follow-up

The first analytic-control run used 12 tasks per control/type cell (108 total)
and the predeclared 0.02 margin. Easy and nonlinear controls behaved as expected,
but binary pure-noise improvements were too uncertain to exclude a 0.02 gain:
linear 95% interval [-0.0035, 0.0382], forest [-0.0048, 0.0447]. The overall screen
was `INVALID`; these intervals do not establish signal in the noise fixture.

The run also exposed a design weakness: absolute context gains or forest/linear
gaps can appear for easy controls. The revised nontriviality criterion above
requires excess over independent easy controls. This is a declared protocol change,
not a retrospective PASS under the first protocol.

A single fixed follow-up used 100 fresh tasks in **every** control/type cell
(900 total), starting seed namespace 2,910,000, with unchanged analytic equations,
learners, context sizes, bootstrap method and margin. It is not a loop that keeps
sampling until a favorable result appears. Preserve the first result and report
the follow-up outcome whether PASS or INVALID. Candidate screening must use the
revised frozen protocol and remains separate from this control validation.

The fixed follow-up completed: all nine control/type cells passed their declared
control checks. Both experiments and per-task receipts are retained in
[PR #228](https://github.com/Avistian/r0/pull/228). This validates the selected
probes against these analytic controls; it does not certify every generator or
establish downstream training benefit. The first INVALID result remains part
of the evidence.
