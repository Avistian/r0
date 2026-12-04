# Explicit solvability mixtures from shared learning-curve reports

`select_solvability_reports` consumes retained outputs of the existing
`probe_learning_curve(task, protocol)` API. It adds no learner and accepts no task
or query-label tensors. The policy classifies candidates by a caller-chosen
model/budget, draws categorical requests and retains selected and unfilled draws.
It is opt-in; the report-only learning-curve API and generator defaults are unchanged.

[LimiX v1 §4.2](https://arxiv.org/html/2509.03505v1#S4.SS2) describes high/moderate/low
solvability categories with Gaussian-sampled categorical parameters. It does not
publish the category metric, cutoffs, Gaussian parameters, positivity transform or
exact selection implementation. This module is a named **r0 adaptation of
L1.boundary.04**. Gaussian logits followed by softmax are an explicit reconstruction
choice, not a disclosed paper probability law. Switching between graph-aware and
solvability-aware policies remains a separate caller decision.

## Explicit policy

`SolvabilitySelectionPlan` requires the shared `LearningCurveProtocol`, selected
training size, model (`linear` or `forest`), two skill cutoffs, three Gaussian logit
means/scales and requested draw budget. Category order is **low, moderate, high**.
Each category's scale may be zero for an explicit fixed logit. No source defaults
are inferred.

For the selected budget, every requested repeat must be available. The selector
recomputes mean model/constant losses from the retained per-row loss arrays, not
from an untrusted summary field. Skill is `1 − model_loss / constant_loss`.
Regression uses the shared bounded squared-error loss; classification uses label
error, not AUROC. The original loss definition remains in each candidate record.
A zero constant loss makes relative skill undefined and keeps the candidate
unavailable; it does not turn a trivial constant task into a low-skill task.
Other budgets may remain unavailable without invalidating a fully measured chosen
budget; the original report status/reason remains visible.

Skill below the lower cutoff is low, from the lower cutoff through below the upper
cutoff is moderate, and at/above the upper cutoff is high. These are **probe-relative
categories**. Linear/forest failure at a small fixed budget does not prove that a
task is noise, unlearnable or intrinsically hard. Classification error, bounded
regression error and their baseline ratios have different practical meanings.
Choose thresholds for the stated task regime rather than treating them as universal.

One local random stream draws the three Gaussian logits; scalar softmax turns them
into probabilities. A second stream draws all requested categories before seeing
pool availability. A third chooses uniformly without replacement within each
requested category. Empty or exhausted categories produce `unfilled-category`
records. There is no reroll, reweighting over present categories or duplicate
consumption to make the draw budget appear complete.

```python
from r0.modules import generation as g

protocol = g.LearningCurveProtocol(
    train_sizes=(16, 32),
    validation_rows=16,
    repeats=2,
    max_rows=128,
    forest_trees=8,
    forest_depth=4,
)
reports = tuple(g.probe_learning_curve(task, protocol) for task in candidate_tasks)
plan = g.SolvabilitySelectionPlan(
    protocol,
    "forest",
    32,
    (0.1, 0.5),
    (-0.2, 0.0, 0.2),
    (0.2, 0.3, 0.4),
    draws=12,
)
receipt = g.select_solvability_reports(reports, candidate_ids, plan, seed=19)
chosen_tasks = tuple(candidate_tasks[i] for i in receipt.selected_indices)
```

The caller must inspect `receipt.status`, every probe status and every draw status.
The receipt retains all candidates, selected-budget fold identities/losses, source
status/reason, skill/category, logits, probabilities and ordered selections.
`solvability_selection_from_dict` replays the policy against the original reports
and candidate IDs and rejects altered losses, controls or draws. Retain the full
public learning-curve reports separately; unrelated budgets and prediction arrays
are not duplicated in the selection receipt. Candidate IDs must be unique, and
the finite policy admits at most 64 candidates and 64 draws. Shared probe limits
still govern actual learner execution.

## Retained independent witness

[Manifest](examples/solvability-selection/manifest.json) freezes seven generated
candidate tasks before probing: regression at noise ratios 0/0.5/5, binary at
separations 0/4, one multiclass case and one deliberately insufficient-context
case. All seven saved tasks are retained; there are no proposal rerolls.

[Summary](examples/solvability-selection/summary.json),
[plan](examples/solvability-selection/plan.json),
[draw receipt](examples/solvability-selection/selection.json) and
[packet hashes](examples/solvability-selection/hashes.json) retain the observation:
**six available, one unavailable; 12 requested draws, five selections, seven
unfilled draws**. The first six candidate proxy categories were high, moderate,
low, low, high, low; this is a finite observation, not an asserted difficulty law.
All candidate records remain in `probe-0.json` through `probe-6.json` beside the
summary. Independent scalar loss ratios and softmax arithmetic agree, and the
same task's saved and online public learning curves match exactly.

```sh
python scripts/run_check.py python scripts/verify_solvability_selection.py \
  --out /tmp/solvability-witness-new
```

The complete local packet `/tmp/issue29-solvability-bound` includes all task archives,
all curve reports and the complete unpartitioned selection receipt. Production
module/parser/driver hashes bind it to the implementation and the shared curve
API. Eleven focused tests cover cutoff ties, exhaustion, unchanged category draws
when a category is absent, undefined skill, incomplete repeats, tampering, actual
shared-probe query-label invariance and overlap refusal. No TabPFN signal or
external/real data participates, and downstream benefit remains NOT_MEASURED.
