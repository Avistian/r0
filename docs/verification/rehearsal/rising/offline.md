# Release the training worker before development scoring

In the two rehearsals the CPU evaluator ran on the operator's computer.
The paid function still waited for its reply. The control spent 4,092
worker seconds at the C exit and only 479 active seconds learning in C.
That difference is large enough to distort both the cost and our diagnosis
of throughput. A stopped operator process could also lose the exit before
the worker saved the final resumable checkpoint.

## What stays in the training call

A new rehearsal uses the [deferred monitor](../../../../scripts/graph_supply/deferred.py).
A fresh volume name and a different validation protocol keep this path
separate from the two measured histories.

1. Check every microbatch loss and the unmodified gradient norm. Keep the
   existing loss and gradient spike alarms. After each optimizer step,
   check the changed specialist's maximum absolute weight for nonfinite
   values before taking another input. Refuse nonfinite checkpoint state,
   including optimizer tensors.
2. Run the fixed 256 synthetic problems at step zero, every 1,000 combined
   updates and at stage exit. Keep the reference scores per task. A drop
   beyond the original tolerance still stops the learner.
3. At step zero, every 5,000 combined updates and at the final step, save
   both specialists' weights, configs, stage, update count and fingerprint.
   Bind the file's SHA-256 digest to the review request. Share a snapshot
   when a regular review coincides with the stage exit.
4. Save the paired model, optimizer and source journal at a fully applied
   window boundary. Keep three generations for recovery. Publish the
   completed files before the index. The remaining request to the parent
   process commits the evidence volume. No scoring service participates.
   End the single-use worker call, then fetch the verified files.

A request means **pending**. A committed pair can exist without permission
to start the next stage. A full reviewed checkpoint is also required for
the final release decision. A development pass alone cannot override speed,
memory or budget limits.

## Score on a separate CPU

Use a verified local stage folder from a new rehearsal. In the project's
Python environment set `PYTHONPATH` as in the main lesson. The following
command reads one saved stage and writes local receipts only.

```sh
python -m rehearsal.offline_review --stage-dir "$run/A" \
  --tables "$local_development" --threads 4
```

The [reviewer](../../../../scripts/rehearsal/offline_review.py) scores the
same nine-dataset slice at a 2,048-label cap on its 5,000-step clock and
all 48 development datasets at both ends of a stage. Label caps are 4,096,
10,000 and 60,000. These differ from the training table row caps. Every
dataset has two fixed splits. Neither reporting holdout is part of this
process. The worker archive excludes the development reader and evaluator.

The operator may score an earlier downloaded prefix while a later segment
runs. For a simpler workflow, do the full review after the final segment
of each stage. Scoring can restart from complete, digest-bound scope
results. It reruns an interrupted scope. If the checkpoint changes while
a review is running, rescore the new head using those finished results.
A stopped local evaluator leaves the last reviewed checkpoint intact.

* **PARTIAL** means all currently due checks passed but the stage is open.
* **PASS** requires the final pair, all scheduled results and the same
  gate decision when reconstructed. Both the local launcher and the
  training process verify prior completed stages before transfer. Only
  aggregate receipts travel with the next segment.
* **REJECT** blocks a subsequent launch from this stage, including
  continuation from another prefix in that stage directory. Two
  consecutive increases on the fast slice or any worsening at the full
  boundary still rejects. Delayed scoring may detect a stop after extra
  updates have been computed. Isolate that work and do not promote it.

Review results live in `offline/` under the exact training checkpoint
digest. The retention index identifies the best fast result and last three
fast pairs plus the latest requested pair. Pending snapshots remain available.
The development history attributes its seconds to the CPU reviewer and
zero review seconds to the training worker. Saving and copying model
files still costs worker time.

## Evidence and limits

[Paired session tests](../../../../tests/generation/test_graph_validation_gates.py)
train tiny models, resume them and exercise an actual transition.
[Operator tests](../../../../tests/generation/test_rehearsal_deferred.py)
inject a local timeout, a changed checkpoint, bad weights, malformed
evidence and failed decisions. I also replayed all 20 recorded review results from both rehearsals
through the new request checks. I matched the digests of the 14 requested
snapshot files, checked each tensor fingerprint and recomputed all six
stage decisions. Every decision matched the original. This replay used
the saved scores. It did not repeat inference or alter either training
history.

Both archived GPU runs used synchronous checks. The cost study removes the measured
review waits while retaining other overhead. A larger run needs an explicit
test of checkpoint transfer, retained volume size and the new inline
check overhead before any claim about speed.
