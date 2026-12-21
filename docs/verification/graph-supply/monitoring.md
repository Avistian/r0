# Catching a failed training run before the next stage

A falling training loss did not prevent regression collapse in the
[first architecture experiment](../issue35/README.md). Check a fixed
problem before the first update, during training and before handing
the weights to the next stage. Training sees only synthetic rows.
An offline reviewer receives a copy of the model and returns scores.
The [measurement plan](../issue35/monitoring-plan.md) was fixed before
running the two new development splits.

| Trigger | Question | Action |
|---|---|---|
| Every optimizer update | Are the loss and gradients finite? Do spikes repeat? | Apply the [existing safeguards](stability.md) immediately. |
| Step 0, every 1,000 updates and stage end | Can the two heads still solve the same synthetic questions? | Stop the paired session on nonfinite results, incomplete coverage or a task more than 0.02 below its entry Skill. |
| Step 0 and every 5,000 updates | Is performance deteriorating on the fast slice of the development panel? | Stop on a second consecutive increase in task-balanced relative loss. Ties and decreases clear the streak. |
| Entry and exit of each stage | Did loss worsen at this stage's evaluation context? | Block transfer if the full endpoint loss exceeds entry loss. Apply the other stage gates as well. |

Count completed optimizer updates summed across the two specialists
within a stage. Count neither individual microbatches nor the tables in
an accumulation window as updates. A model can have one specialist
with pending gradients during a review. Take a read-only weight copy
and defer a recovery checkpoint until both windows have flushed.

## Wire the reviewer into an operator-owned session

Use the [paired campaign setup](../../../scripts/graph_supply/README.md)
for the windows, inventory, plans and allocation. Give each stage a
fresh directory. For a local session with the 48 authenticated
development tables available to the isolated evaluator, construct the
session as follows.

```python
from graph_supply.dev_worker import LocalReviewer
from graph_supply.paired_session import Session

session = Session(
    stage_dir,
    windows,
    plans,
    inventory=stage_inventory,
    layout=allocation,
    reviewer=LocalReviewer(local_development_directory, threads=1),
)
```

Pass this session and the same windows to the calibrated consumer.
The reviewer runs synchronously in a separate CPU process. Its input
is a digest-checked snapshot. Its return value contains a matching
digest and strictly checked aggregates. The caller does not receive
real training examples, labels or predictions. A missing, corrupt or
unexpected result blocks progress. An allocated campaign cannot start
or resume using the older synthetic-only callback. A checkpoint made
without the required reviews cannot advance to another stage.
With a remote learner use an
operator-side handoff implementing the same callable
`(snapshot, sha256, scope)`. Never stage a development directory on
the training worker. In #35 the first three fast assessments used
checkpoints already saved at 0, 5,000 and 10,000 updates. These
retrospective checks blocked a new submission if the history failed.
The last 5,000-update block ended before the local 15k check, which
had to pass before ranking. No GPU waited for those scores. The
general session does not provide a remote transport.

Keep the three most recent recovery states, their journal and the
manifest together. They contain both specialists, optimizer states,
health histories, validation history and the table cursor. To recover
use fresh windows, the same arguments and `resume_run=True`. Choose
`previous=True` explicitly after damage to the latest slot. The third
slot requires `older=True` and damage to both newer slots. Use the same
generation for the input replay. The code checks the committed prefix
and the state of the manifest again before replacing any generation.
It cannot advance from a failed full review. Replaying a reviewed
step requires identical weights. Stop evidence remains in the index.

Separately, `reviews/index.json` identifies the latest three fast
reviews and the lowest fast loss, preferring the earlier step on a
tie. Keep their weight snapshots. These are inspection or deliberate
weight rollback points. They do not contain optimizer moments or
unflushed gradients. Use the recovery states for an exact resume. No
automatic rollback, restart or paid retry follows a safety failure.
Do not substitute a best snapshot for the declared comparison endpoint.

## What a result means

The [synthetic panel](../../../scripts/graph_supply/fixed_probe.py)
contains 256 independently addressed, eight-feature problems with linear,
nonlinear and discrete interactions. Classification cutpoints and
regression scaling use only labeled rows. Use the first three quarters
except at 60,000, where the learner takes 48,000 labeled rows and
12,000 queries. Inputs are
prepared in model coordinates. Query targets enter only the scorer.
The panel checksum covers the numerical features and targets.
The generator, optimizer and training sampler share no random stream.

| Total rows | Binary | Multiclass | Regression |
|---:|---:|---:|---:|
| 1,024 | 60 | 60 | 60 |
| 4,096 | 18 | 17 | 17 |
| 10,240 | 6 | 6 | 6 |
| 60,000 | 2 | 2 | 2 |

Record classification Brier loss or regression RMSE, prediction spread
and Skill against the context constant. Average table Skill within a
height, then give each height equal weight per task. Two long tables per
task are an early warning. They cannot establish accuracy at 512
features. A frozen question set can expose a change in what the model
learned. Verify suspected changes to the generator from the input
receipts, admission rates, source digests and schedule independently.

The [local evaluator](../../../scripts/graph_supply/dev_panel.py)
computes classification log loss and accuracy above uniform guessing
divided by the headroom above guessing. It measures RMSE in original
units and R² on regression queries. For a common stop statistic, divide
each log loss or RMSE by the error of the corresponding context-only
constant. Average the two splits per dataset, datasets per task, then
the three tasks equally. For example, losses 0.50 → 0.52 → 0.51 → 0.53
leave one consecutive increase. A further 0.54 blocks the next update.
The decision uses the full set in scope, including shorter contexts.
For the three boundary checks the reviewer also computes mean relative
loss separately at the cap and below it. Each split has equal weight
within each group. Recombining these two groups by dataset count must
give the same mean as combining the three task means with weights
29, 7 and 12. The stopping rule still gives each task equal weight.

The fast slice uses three datasets per task, selected by size and
width before scoring. The full panel always uses all 48. Real tables
have fixed size. Reserve 128 query rows and cap the rest. The two
query sets are disjoint. The contexts grow by prefix within each split.
A held-out query from one split may be labeled in the other split.

| Check | Training ceiling | Evaluation context cap | Datasets at cap | Shorter | At cap by binary / multiclass / regression |
|---|---:|---:|---:|---:|---|
| Fast | varies | 2,048 | 6 of 9 | 3 | 2 / 2 / 2 |
| A | 4,096 | 4,096 | 29 of 48 | 19 | 20 / 2 / 7 |
| B | 25,000 | 10,000 | 21 of 48 | 27 | 14 / 1 / 6 |
| C | 60,000 | 60,000 | 5 of 48 | 43 | 4 / 1 / 0 |

No real regression dataset in the panel can test 60,000 labeled
rows. Use the corresponding synthetic check as a separate observation.
The D16 reporting panel and #25 are excluded from all these checks.
Reserve them for a single final evaluation. Do not tune the prior from
the fast slice or the full development checks.

## Reproduce the local check

Use an existing, authorized local copy of the 48 datasets only. A
different inventory or file digest fails before model scoring. Choose
new work and output paths. The fixture generates a small randomly
initialized model and exercises the whole reviewer. It never trains.

```bash
export PYTHONPATH=src:scripts:scripts/mixture366:scripts/mixture367
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1
python -m graph_supply_audit.dev_monitor --tables "$TABLES" \
  --run outputs/reviewer-check --out outputs/reviewer-summary.json
```

The [fixture record](review-fixture.json) reports wall times for the
256 synthetic tables and 306 development splits. The latter include
separate elapsed times with the subprocess handoff. The synthetic time
excludes model cloning. This was an untrained CPU fixture on a busy
machine. Use the actual training logs to estimate GPU overhead and
charge the time spent waiting for any synchronous reviews. A 1–2%
overhead is a target that must be measured for each configuration.

## Check whether shorter contexts distort the conclusion

The [second fixture](review-lengths.json) repeated the same model,
256 synthetic problems and 306 development splits. The split digests
and common development aggregates matched the earlier run exactly.
A less busy host gave much shorter elapsed times. Compare the two
timings before predicting overhead from a single CPU measurement.

| Stage | Datasets at cap | Mean relative loss at cap | Shorter datasets | Mean relative loss below cap | CPU time with handoff |
|---|---:|---:|---:|---:|---:|
| A | 29 | 2.00017 | 19 | 1.32376 | 29.30 s |
| B | 21 | 2.08051 | 27 | 1.46707 | 74.07 s |
| C | 5 | 3.63028 | 43 | 1.51724 | 493.15 s |

These figures exercise an untrained network. Membership changes with
the cap, so this table cannot establish the effect of longer context
on the same problem. The fast review retains its original summary
fields and historical digest. Only the full stage reports add a
separate loss for shorter contexts.
