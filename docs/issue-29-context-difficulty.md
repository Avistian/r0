# Matched tree responses and context-only difficulty evidence

A weak learner's failure does not distinguish nonlinear structure from random
labels. This bounded experiment compares the existing `probe_context` diagnostic
with an explicitly authored decision-tree learner on the **same context folds**.
It neither filters tasks nor uses query labels to choose configurations.

## Fixed experiment

Eight declared seeds generate six cases each, with exactly matched observed rows
within a seed: 512 context and 64 query rows, two Gaussian features. All 48 cases
remain in the report. Each tree family requests one depth-two tree (four-leaf
budget); the report records realized depth/leaves rather than assuming budget
means identical functions.

| Case | Construction and role |
| --- | --- |
| Easy linear | `f(x)=x0`, no observation noise; easy control. |
| Oblivious XOR | Two shared zero-threshold levels; leaves −1,+1,+1,−1. Independent Boolean formula checks every surface point. |
| Direct | Existing recursive sampler with min/max depth two and ancestor-consistent thresholds in [−2,2]. |
| Oblivious | Authored shared levels selecting features 0 then 1, uniform thresholds in [−1,1], Gaussian leaves. Explicit r0 comparison law, not the complete I2 source sampler. |
| Fitted | Existing independent DT fit on 128 synthetic Gaussian/random-target rows, depth two, best splitter; fit receipt retained. Episode rows are never fitting rows. |
| Pure noise | Zero frozen signal plus independent unit Gaussian structural noise; irreducible control. |

`SyntheticProbeProtocol(max_rows=512)` supplies alternating context fit/holdout
indices and the existing constant/linear/stump predictions and bounded loss proxy.
A separate, fixed `DecisionTreeRegressor(max_depth=4, min_samples_leaf=4,
random_state=0)` uses those exact indices. Its skill is
`1 − MSE(tree) / MSE(context-fit-mean)` on held-out context; null if the denominator
is zero. This author-defined comparator is not a new policy API, learning curve,
or replacement for the existing proxy. Hyperparameters are fixed in advance.

Changing every query feature and label, and privileged scores, must leave the
complete learner report identical. Changing context labels must affect it. No
query score is computed for learner selection, task acceptance or scheduling.
The mechanism surface is a separate privileged diagnostic, never a learner input.

## Observed bounded result

The [retained summary](examples/tree-difficulty/summary.json) and
[48 per-case rows](examples/tree-difficulty/matrix.csv) report 48 proposed,
48 passed, zero failed and zero training-consumed. PASS means report integrity,
matched rows and replay checks passed; it is **not** task suitability acceptance.

| Case | Mean weak-probe difficulty (ppm) | Mean context-tree skill | Skill range across eight seeds |
| --- | ---: | ---: | --- |
| Easy linear | 15 | 0.986 | See per-case rows |
| Oblivious XOR | 495714 | 0.807 | 0.260–0.996 |
| Direct | 233633 | 0.915 | 0.747–0.988 |
| Oblivious | 228024 | 0.987 | 0.935–1.000 |
| Fitted | 186378 | 0.920 | 0.760–1.000 |
| Pure noise | 350764 | −0.147 | −0.262 to −0.036 |

The nonlinear XOR control looks harder than noise to the weak probes while the
fixed tree learner predicts it better than the context-mean baseline. The seed
range is substantial: this is a finite learner witness, not a universal
learnability guarantee. The random-target fitting procedure still yields a frozen
piecewise function that another tree can learn on fresh rows. No threshold here
certifies that a task is hard enough for foundation-model training, and no
source family is automatically admitted or excluded.

An [initial verifier rejection](examples/tree-difficulty/draft-rejection.json)
retains two failures in twelve draft cases: NumPy threshold scalars failed strict
frozen-record type admission. Converting those authored scalars to Python floats
fixed the harness; no seed or difficult case was removed. It is separate from the
final 48-case denominator, not an invisible generator retry.

## Reconstruct the evidence without pytest

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python scripts/run_check.py python scripts/verify_tree_difficulty/run.py \
  --out /tmp/tree-difficulty-new
```

The destination must not exist; `--seeds` accepts 1–16 and defaults to eight.
Failures stay in per-case files and force a nonzero exit. Each successful case
retains the saved task, frozen mechanism/fit receipt, exact context fold indices,
holdout predictions/labels/losses, 33×33 matched-grid responses, and a local
`surface.html` hover viewer. The noise surface shows its zero conditional mean,
not its random observed labels. Colors scale separately for each surface.
The viewer uses no external scripts or network calls; browser rendering has not
been separately verified. Raw numeric arrays remain directly inspectable.

Archives reopen and regenerate the exact inputs/targets through the public API.
Hashes cover the packet; the summary binds source, verifier contents and installed
versions. The timing column combines construction, task generation and surface
calculation; it is not isolated fitting throughput. Production/GPU throughput,
long-running online stream readiness and downstream training benefit are
NOT_MEASURED. Paper/checkpoint equivalence is NOT_VERIFIED. This contributes local
saved/replayed examples and difficulty evidence to #29; it does not close #28/#29/
#30 or authorize paid experiments.

Exercise: why can the weak-probe XOR difficulty exceed the noise difficulty?
The linear and median-stump hypothesis classes cannot express XOR; a depth-two
interaction can. Inspect the XOR surface quadrants and the retained context
predictions to check that explanation. At exactly zero, the split uses the left
route (`<=`); changing a feature across zero changes the XOR sign unless the other
feature crosses too.
