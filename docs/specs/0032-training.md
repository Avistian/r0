# Issue 32: bounded learning and checkpoint recovery

Status: accepted on 2026-12-10. The user accepted all 27 decisions across seven
interview rounds and explicitly confirmed the consolidated specification.
Implementation authorized by `$implement #32` on 2026-12-10. This document is the authoritative accepted
scope for
[issue 32](https://github.com/Avistian/r0/issues/32).

## Accepted decisions

### Learning evidence

Deliver the training loop and user-started Colab notebook for the existing tiny
learner, covering regression, binary classification and multiclass classification.
Completion requires finite updates, one-batch overfitting, held-out comparisons
against exact predictive oracles, and better predictions with informative context
labels than with shuffled context labels. Learning thresholds must be declared
before acceptance runs; falling training loss alone is insufficient. Beating
TabPFN is outside this issue.

### Resource profiles

Separate laptop verification from the initial Colab experiment. The CPU smoke
ceiling is five minutes; the initial Colab training ceiling is thirty minutes.
Both profiles have explicit step and memory limits below. Expose
the limits in the notebook and save progress before an orderly stop. Measure
throughput before choosing a larger run. These limits do not authorize spending
credits or agent-started cloud execution; ADR 0013 continues to apply.

### Recovery guarantee

Under the same software and device configuration, interrupted/resumed training
must match uninterrupted training in task order, optimizer state and learning-rate
schedule, with parameters and predictions compared using predeclared tolerances.
Record a change of GPU type as a continuation without claiming identical numerical
results. Work after the last complete checkpoint may be replayed.

### Tracking

The minimum shared identity contract with issue 34 is: stable training-run
identity and separate execution attempts. Local logs and checkpoints are
authoritative. Support disabled and offline tracking; a tracking failure is visible
but does not by itself stop training. Include W&B integration. The user explicitly
approved adding its SDK dependency in the specification; installation and
implementation are authorized by the user's subsequent implementation request.

### Training populations

Separate controlled learning checks from broader generator experiments. Use small
exact-oracle tasks for regression and classification, plus feature-dependent tasks
designed to expose shuffled-label failures. Make broader synthetic generators
selectable in Colab with an explicitly recorded mixture. Controlled success does
not establish quality across the generator portfolio. Count-only classification
oracles cannot establish feature/label association use: shuffling preserves counts.

### Losses and weighting

Use cross-entropy for classification and pinball loss for the existing nineteen
regression quantiles in context-standardized target units. Average query losses
within a task and then average tasks. Give regression, binary classification and
multiclass classification equal initial weight; report each type separately.

### Optimization and numerical failures

Start with AdamW, learning rate 0.001, weight decay 0.01, constant learning rate,
and gradient-norm clipping at 1.0. Record the norm before clipping. Abort on nonfinite
loss, gradients or updated parameters; preserve the failing task and last valid
checkpoint. These settings are explicit starting choices, not optimality claims.

### Checkpoint transaction

A checkpoint represents fully completed optimizer steps. Save model, optimizer,
random state, task-stream position and counters as one consistent state after an
update. Interrupted writes must leave the preceding checkpoint usable. Prefetched
tasks do not count as trained. Resume replays work after the last valid checkpoint;
logs identify replay so committed task counts are not inflated.

### Fixed reference architecture

Keep issue 31's architecture fixed for this issue. Retain the representation
counterexamples below and measure their oracle gaps; do not promise near-zero
oracle error where the representation prevents it. Learning acceptance requires
measurable improvement. Use fixed context counts for initial classification
learning checks. Representation changes belong in issue 35's architectural
comparisons, not an implicit change to this training implementation.

### Checkpoint cadence and retention

Checkpoint after 25 optimizer steps or 60 seconds, whichever comes first, at the
next completed optimizer-step boundary. Also checkpoint on orderly stops and
completion. Keep the latest two valid checkpoints. The one-minute recovery window
is approximate: an in-progress step and checkpoint write can extend it, and an
unexpected disconnect cannot trigger a guaranteed final save.

### Logging and checkpoint destinations

Write a local record for every optimizer step. Send aggregated training metrics
to W&B every ten steps and explicitly mark checkpoint, resume and failure events.
Tracking defaults to offline; online tracking is explicitly enabled in the notebook.
Checkpoint files stay local or in a user-selected Drive folder. W&B checkpoint
uploads default to disabled. Preserve local evidence when tracking is unavailable.

### Controlled sampling laws

Initially use eight context rows and four queries per episode:

- Binary: Beta(1,1) class probability, followed by conditionally independent labels.
- Multiclass: symmetric Dirichlet(1,1,1) probabilities over three declared classes,
  followed by conditionally independent labels.
- Regression: zero-mean RBF GP, signal variance 1, length scale 1, observation-noise
  variance 0.1, and inputs sampled uniformly on [-2,2].

Implement samplers matching the oracle laws exactly. Do not silently substitute
the general GP generator with its additional transformations. Train on sampled
query outcomes; posterior answers are diagnostic references, not training targets.

### Execution ceilings

Use the teaching model for the first acceptance runs on both CPU and Colab.

| Limit | CPU smoke | Initial Colab verification |
| --- | --- | --- |
| Optimizer updates | 256 total | 3,000 total |
| Elapsed time | 5 minutes | 30 minutes |
| Host memory | 2 GiB | 8 GiB |
| Execution | One CPU thread | One GPU, float32 |

Stop at the first limit. The Colab allowance covers all verification stages and
resumed attempts together, including generation, validation and checkpointing.
Report installation time separately. Cap GPU allocation at 75% of device memory.
Reaching a limit produces an explicit incomplete/failed result, never an automatic
extension. Larger model presets remain available for separately configured
experiments; they are not covered by the initial acceptance-run authorization.
No paid execution has been authorized by these design decisions.

### Recovery comparisons

Compare the short uninterrupted/resumed pair at every subsequent optimizer step.
Require exact task IDs, counters, learning rates and saved random states. Compare
model parameters, optimizer tensors and predictions with rtol=1e-5, atol=1e-6 under
the same software/device configuration. Record maximum differences. Do not loosen
tolerances after observing a failure.

### Run identity across changes

Changing model, training mixture, loss or optimizer settings creates a new run,
linked to its parent checkpoint where applicable. Ordinary restarts retain the
run ID and create a new attempt. Device changes are recorded explicitly and lose
the same-device numerical-equivalence claim.

### Held-out learning acceptance

Freeze 256 held-out episodes per task type, separate from training. Use three
predetermined training seeds and evaluate each final checkpoint. For every task
type, all three seeds must improve over their own initialization, and the median
result must have at least 5% lower loss than both initialization and a context-free
prior predictor. Use cross-entropy for classification and original-unit pinball
loss for regression. Report oracle distances separately, preserving representation
limits. Retain all seeds; do not select a best checkpoint or rerun until one passes.
These are development diagnostics, not sealed benchmark results.

### One-batch overfitting acceptance

Construct a fixed noise-free, learnable batch covering all three task types, with
no contradictory labels for indistinguishable inputs. Require at least 90% loss
reduction for each type and 100% classification query accuracy. Save before/after
predictions. This is an optimization check, separate from noisy-task generalization.

### Shuffled-context acceptance

Use GP regression for the designated feature/label association check. Compare the
same held-out queries with correct versus permuted context labels, preserving label
counts and values. Predetermine permutations that actually change assignments.
Require correct-context pinball loss to be at least 10% lower than shuffled-context
loss. Report the same comparison before training so architectural sensitivity is
visible. Count-based binary and multiclass tasks should remain unchanged under
permutation and cannot establish feature/label association use.

### Failed acceptance and revisions

If the criteria do not pass within the agreed limits, retain an explicit failed
acceptance attempt and its traces, then diagnose it. Do not silently relax
thresholds, enlarge budgets, change architecture or select easier held-out tasks.
Revised experiments need an explicit specification revision and new run identity.
Acceptance targets are proposed requirements, not measured feasibility claims.

### Colab verification allocation

Within the aggregate 3,000-update / 30-minute cap, allocate:

- Three learning runs of 800 updates each (2,400 updates).
- Three one-batch overfitting checks of 100 updates each (300 updates).
- One recovery pair: 100 uninterrupted updates versus 40 + restart + 60 updates
  (200 updates executed across the pair).
- Up to 100 updates reserved for failure-injection checks.

Each ordinary controlled learning update includes one episode of each task type.
Replayed updates count toward the execution allowance. Insufficient time means
incomplete evidence, not an automatic extension.

### Scoring details

Each of the three seeds must independently pass the 10% correct-versus-shuffled
GP-context improvement gate. For the 5% held-out learning gate, calculate per-seed
relative improvement against initialization and the context-free baseline, then
take the median separately for the two comparisons. Average scores equally over
episodes. Report predictive regression scores using decoded quantiles and report
raw quantile crossings separately. Evaluate at initialization and completion;
intermediate diagnostics cannot select a winning checkpoint.

### Failure demonstrations

Retain inspectable evidence that an interrupted checkpoint write leaves a usable
prior checkpoint; a restart after an update but before its checkpoint replays
the correct tasks without inflating committed counts; a deliberately broken
attention mask fails the designated isolation check; and W&B unavailability
preserves local records while training continues. Retain the injected failures
and subsequent successful recovery traces.

### Delivery and issue closure

Deliver shared `r0 train` implementation and a Colab notebook with configuration,
resume controls, plots, downloadable evidence and optional Drive persistence.
Local verification can establish implementation review readiness. Issue 32 stays
open until required learning/recovery evidence and a user-started Colab walkthrough
are recorded. Missing hosted evidence remains NOT_RUN. Preparing the notebook
does not authorize consuming credits.

### Broader generator experiments

Reuse existing generator configurations with editable controls. Offer documented
polynomial, periodic, forest and mixed-family examples, plus supported standalone
generator requests. Expose task type, shapes, mixture weights and seeds. Preflight
against the selected learner; never silently truncate data or change the mixture.
Broader experiments are separate from the controlled acceptance runs. Example
mixture weights are authored examples, not scientifically selected production weights.

### CPU smoke allocation

Use one predetermined seed for a 100-update overfitting check, a recovery pair of
50 uninterrupted versus 20 + restart + 30 updates (100 executed updates), and up
to 56 further updates for failure checks. The total ceiling is 256 updates,
subject to the five-minute and memory ceilings. Passing establishes CPU smoke
evidence, not the full three-seed Colab learning result.

### Checkpoint integrity and publication

Use versioned manifests, file hashes and validated tensor metadata, publishing a
completion marker last. Save model, optimizer, RNG, generator positions,
configuration and source/environment identities as one consistent state. Verify
before loading; explicitly report any fallback to a preceding valid checkpoint.
Incompatible or incomplete state is not silently repaired or treated as a new run.
Local/Drive storage holds working recovery checkpoints. Designated published
checkpoints go to GitHub Releases under ADR 0009, never git. Drive recovery needs
its own hosted verification; local filesystem behavior does not prove durability.
Rotating two working checkpoints must preserve designated published artifacts and
all attempt records. Release publication is separate from preparing local artifacts.

### Tracking identity and review bundle

Each execution attempt has its own W&B record, grouped under the stable training
run ID. Entity/project are notebook settings. Preserve offline records; do not
automatically upload when tracking is disabled or offline.

Provide a downloadable bundle with configuration and hashes, task identities,
step/loss/gradient traces, resource measurements, oracle/shuffled-context
comparisons, recovery differences and representative predictions. Include an HTML
report with plots and explicit PASS / FAIL / INCOMPLETE / NOT_RUN outcomes. Keep
earlier attempt records when rotating checkpoints. Missing measurements are
explicitly unavailable, never zero or an inferred success.

## Implementation constraints derived from the accepted decisions

- Share `r0 train --config ... --out ...` and explicit resume behavior with the
  notebook. Use strict versioned configuration and shared generator requests;
  do not implement a separate notebook training loop.
- Train classification on logits for declared valid classes. Train regression on
  the raw, unsorted quantile heads and context-standardized query targets, averaging
  across the nineteen levels. Align targets to retained query IDs after masking.
  Decoded sorted quantiles are for predictive reporting, not the training loss.
- The context-free baselines follow the controlled laws: class probabilities 1/2
  or 1/3 and Gaussian observation quantiles with mean 0 and variance 1.1. Compare
  GP quantiles using observation uncertainty, not latent-function uncertainty.
  The learner has no density head; do not invent a learner Gaussian NLL.
- Freeze seed IDs, task identities, held-out rows, label permutations, overfitting
  fixtures and the experiment manifest before executing acceptance. The same held-out
  bank supports paired comparisons. Held-out query outcomes never guide training
  task selection, model inputs or checkpoint selection.
- The stream currently permits one outstanding item per stream. Coordinate the
  controlled three-task update using separate task-type streams, or an explicitly
  transactional adapter; acknowledge only after a successful update and persist all
  stream positions with that update. Do not claim prefetch state establishes training.
- Keep committed progress separate from physical execution cost. Replayed and
  failed update attempts consume budget even when they do not advance the restored
  step counter. Persist aggregate accounting across attempts; unknown consumption
  must not silently reset the allowance. Count active execution across all stages
  and resumed attempts; disconnected downtime is distinct from execution time.
- Begin orderly stopping early enough to attempt a checkpoint within the budget.
  The deadline does not permit an unbounded final save. If saving cannot finish,
  keep the earlier complete checkpoint and mark the interrupted work explicitly.
  Report observed host/GPU peaks and enforced limits; OOM or incomplete measurement
  does not establish compliance. Measure the training process and its workers.
- Preserve JSON/NPZ-style non-executable artifact loading, schema checks and content
  hashes. Restore all RNG state actually used, including the selected device and
  generator streams. Same-device equivalence requires deterministic execution;
  unsupported deterministic operations fail explicitly rather than weakening checks.
- Keep training diagnostics outside the frozen evaluation module and protected
  result paths. The owner-controlled private challenge stays outside this work.

## Known source limits and verification prerequisites

Source inspection of main at `3068da06faeb9522c5b4d004dab058aa14129df9`
identified representation limits, not measured training outcomes:

- Duplicating identical context rows does not change normalized attention outputs,
  but changes a beta-Bernoulli posterior: one head under Beta(1,1) gives 2/3,
  two heads give 3/4. The learner does not encode context count explicitly.
- Context target centering discards location before the backbone. With one context
  and query at x=0, zero-mean GP signal/noise variances both 1, changing the context
  target from 0 to 2 changes the posterior mean from 0 to 1. The learner's raw
  inputs are identical and inverse decoding instead shifts predictions by 2.
  Exact agreement on both cases is therefore impossible under this representation.
- Context feature scaling also removes scale relevant to fixed-length-scale GP
  assumptions. The existing general GP generator calibrates sampled functions;
  it must not be assumed to implement the simple fixed-prior oracle law.

These observations follow from model `lib/preprocessing.py`, `lib/layers.py`,
`lib/learner.py`, and priors `lib/exact_gp.py`; executable witnesses remain pending.
Acceptance criteria must distinguish learning improvement from impossible exact
agreement. Round 3 settled that the representation stays fixed under this issue;
its limitations remain visible and architectural changes belong to issue 35.

Issue 24's specification describes a known-answer feature/label mapping challenge,
but this interview has not verified an existing reusable implementation. Do not
infer API availability from its closed issue status or call it a Bayesian oracle.

## Handoff

Implementation is authorized; no paid execution is authorized. This specification is local and
unpublished. After authorized publication, add a
commit-pinned **Approved specification** link to issue 32, verify its contents,
and preserve the rest of the issue body. Do not publish solely to create that link.
