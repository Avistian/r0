# Hosted Drive recovery and supervisor repair

## User-run evidence

The user ran the Drive walkthrough from the original notebook source pin
`380aa3e9bcde9741de4f18e212f2274b1ec92119`, with an ordinary 64-update CPU budget.
The saved run directory was `persistence-20261210T141939Z`.

The first resumed worker rejected a NumPy mismatch: saved `2.4.6`, installed
`2.5.5`. After matching NumPy to the checkpoint, the notebook supervisor raised
`FileNotFoundError` reading `budget.json`. Subsequent user diagnostics showed:

- No active training worker remained.
- `budget.json` existed with 64 physical updates, inactive lease, and the original
  identity `6fb25b0692dc4a6eafdeecbbe929734f`.
- The worker report was PASS at step 64, run ID
  `bec4ea98fd474366a258bbf21c7af189`, attempt ID
  `1a30b65823de481d861a07ad78619faf`.
- The checkpoint was `step-00000064-a97ed139765a4985b2bb24d5813493c2`.
- Recorded worker budget time was 14.640426891999823 seconds and peak host memory
  1,290,276,864 bytes. Supervisor settlement did not finish, so these are not a
  complete supervised wall-time receipt.

The user then executed the following read-only verification and reported PASS:

```python
before = json.loads((out / "before-disconnect.json").read_text())["run"]
after = json.loads((out / "report.json").read_text())
assert before["steps"] == 32
assert after["status"] == "PASS" and after["steps"] == 64
assert after["run_id"] == before["run_id"]
assert after["attempt_id"] != before["attempt_id"]
assert after["budget"]["identity"] == before["budget"]["identity"]
assert before["budget"]["updates"] == 32
assert after["budget"]["updates"] == 64
```

This is user-reported hosted Drive recovery evidence. The agent did not observe
runtime deletion or access Drive, and no new training was requested from the user.
The run confirms recovery continuity, while the parent exception is retained as a
real failure of supervision. File visibility during replacement is a plausible
storage cause; the exact Drive filesystem operation was not traced.

## Reproduction and correction

`tests/cli/test_train_drive.py` calls public `train_document` with a real worker.
An injected parent-side missing-file read reproduces the observed exception.
With the repair, the worker finishes, its complete report reaches the caller, and
supervisor elapsed time is settled into the existing budget. Persistent missing
reads fail closed under the last known lease or a five-second availability bound.
Unexpected monitoring errors kill and reap the worker, then save an explicit
failure report. Where the existing ledger is readable, supervisor time is settled
even when the worker produced no final report. If settlement is unavailable, the
report marks accounting UNRESOLVED and separates any worker budget snapshot from
a settled budget; a worker PASS cannot stand as supervisor success.

`tests/training/test_budget_visibility.py` reproduces a related stale-existence
race during public `Trainer.resume`: the old constructor overwrote a readable
ledger and then rejected its changed identity. Resume and final settlement now
require an existing budget and do not create an allowance from stale metadata.

Reproduce locally, using the repository's configured verification environment:

```sh
python3 scripts/run_check.py pytest tests/cli/test_train_drive.py tests/training/test_budget_visibility.py
```

The revised [hosted procedure](../issue32-v2/hosted-persistence.md) starts its first
phase in a fresh Python process so notebook imports cannot retain an older NumPy
version after installation. Keep one source pin across both phases. Historical
checkpoints still require their original source/environment; no compatibility or
budget checks have been bypassed. Hosted execution of the repaired supervisor is
not claimed by these local regression checks.

## Local walkthrough verification

Both revised procedure phases also ran in separate local CPU processes. The
notebook-side process deliberately advertised a stale NumPy version; the fresh
training worker recorded the installed version instead. Resume reached 64 from
32 updates with the same run and budget identities, a new attempt, and SETTLED
supervisor accounting. Scope: `LOCAL_PROCESS_RESTART_NOT_DRIVE`.

## Full-suite limitation

The full local check completed with 4,203 passed, one failed, one skipped, and six
deselected. The failure was the existing CPU-v2 checkpoint-retention assertion:
interrupted recovery retained steps `[20, 50]` instead of `[25, 50]`, although
recovery comparisons passed. Its retained trace timestamps moved backward:
step 20 was recorded at `1796914565.8492188`, then resumed step 25 at
`1796914565.241904`. Rotation currently sorts directory modification times, so a
wall-clock reversal can discard the newer logical checkpoint. That separate
rotation defect is not repaired here; the full gate is not claimed green.
