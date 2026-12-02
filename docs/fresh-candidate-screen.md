# Fresh context-only candidate screen

All 540 predeclared IDs reached a terminal outcome: 527 reported and 13 refused
construction, with zero pending. All 504 authored tasks reported. Their 42
family/type/regime cells yielded 18 with **nontrivial evidence under probes**, 16
**learnable but no demonstrated excess**, and eight **unresolved/invalid**.
The 36 TabICL-shaped reference tasks yielded only 23 reports (regression 9/12,
binary 7/12, multiclass 7/12); all three reference cells remain unresolved.
There were no replacements, higher-cap retries, task filtering or learner tuning.

This applies the revised [readiness criterion](https://github.com/Avistian/r0/pull/186)
against the independent [900-control packet](https://github.com/Avistian/r0/pull/228).
It is an exploratory diagnostic of finite authored profiles, not whole-catalog,
original TabICL-mixture, source-profile, or downstream training acceptance.

## Fixed design and decision rule

Every task has three features and 256 rows, of which 192 are context. Public
`probe_learning_curve` uses nested training sizes 8/32/128, 64 held-out context
rows, three repeats, 32 depth-six forest trees and ridge 1. The probe seed is
2800099; candidate task seeds start at 3000000, disjoint from controls and the old
corpus. Query labels never select candidates or enter probe fitting/scoring.
Classification reports use classification error, not AUROC. Regression uses the
shared bounded loss `squared_error / (holdout_variance_floor + squared_error)`. The control protocol matches exactly.

There are 12 tasks per family/type/regime. Authored low/higher noise means
regression noise ratio 0/0.5 and classification separation 3/1 respectively.
The recipes retain exact mechanisms; these names do not assert difficulty.
Reference tasks use source-sampled noncausal MLP controls, fixed class counts and
zero categorical conversion probability. This is not the complete causal/70–30
reference mixture. Its source-sampled noise is not pooled with authored regimes.

All 12 reports must be available. A learner must beat its constant baseline with
95% whole-task bootstrap lower gain above 0.02 and either beat the matched easy
control's context gain by the same margin, or (forest only) exceed its
forest-over-linear gain by that margin. Context gain compares loss at 8 and 128;
forest-over-linear compares losses at 128. Candidate and control tasks are
resampled independently, 2000 replicates, seed 2800099. Intervals are percentile
intervals without multiplicity adjustment; they are exploratory per-cell results.
Partial-cell intervals are descriptive only and never satisfy the decision gate.

## Practical interpretation

Low-noise GP, oblivious, polynomial and direct-tree regression/multiclass profiles
showed excess evidence under these probes; low-noise fitted regression/multiclass
also did. Low-noise oblivious binary did, while other low-noise binary profiles
were learnable without demonstrated excess. All six linear cells were learnable
without demonstrated excess. The fixed network only showed excess in higher-noise
regression; its other five cells were learnable without demonstrated excess.
Do not treat every nonlinear mechanism as automatically a difficult training task.

The eight unresolved authored cells are higher-noise binary GP, oblivious,
polynomial, direct and fitted; higher-noise multiclass direct and fitted; and
higher-noise fitted regression. These results do not prove pure noise or intrinsic
unlearnability. Preserve these valid tasks in any stated sampling policy; changing
weights or choosing profiles from this screen needs fresh confirmation for a
scientific claim. The earlier dimensional GP study has a different protocol.

## Reference operational limits

The 13 reference refusals divide into four raw-network working-budget refusals,
seven causal-parameter refusals and two retained-population aggregate refusals.
Default limits are one million parameters/raw numbers and 256 MiB estimated
working storage. The raw construction estimate conservatively includes all
parents/experts/masks, even for an eventual sparse network; it is not measured RSS.
The four raw estimates were 366908416, 439172096, 738180608 and 481057280 bytes.
The cap audit reconstructs only source hyperprior choices and scalar admission
arithmetic, not another task or learner run. The two retained-population failures
remain identified by their exact refusal, without an invented memory measurement.

A safe operational choice is an explicitly bounded authored network profile such
as this screen's width-16 network, with source equivalence qualified. A freely
sampled source hyperprior is not guaranteed to fit default caps. Do not silently
clip its width/depth, reroll it, increase limits, or call the 23 successful cases a
complete reference. No new reference configuration was executed here.

## Evidence and reproduction

[Summary](examples/fresh-candidate-screen/summary.json),
[design and source hashes](examples/fresh-candidate-screen/design.json), and
[cap audit](examples/fresh-candidate-screen/reference-cap-audit.csv) accompany
per-family task metrics and cell intervals, plus per-type/per-metric control
values. All requested IDs, including failures, appear in task CSVs. The local
packet `/tmp/issue29-fresh-candidates-540` retains the manifest frozen before
sampling, terminal outcomes, recipes, archives and raw curves. The independent
controls are `/tmp/r0-fresh-controls-v2`. Full packets can be reconstructed with
these scripts; a numerical reproduction is a new run, not the historical receipt.

```bash
python -m scripts.fresh_candidate_screen.run --out /tmp/fresh-candidates-new
python -m scripts.fresh_candidate_screen.summarize \
  --candidates /tmp/fresh-candidates-new --controls /tmp/r0-fresh-controls-v2 \
  --out /tmp/fresh-candidate-summary-new
```

The observed driver differs from the published driver only by literal-string line
wrapping; both identities are retained. The final summary was recomputed from
retained numeric outputs to split large control CSVs; no learners were rerun.
Static checks cover these scripts/docs. No production code changes, GPU jobs,
training steps, or downstream model-benefit measurement are part of this packet.
