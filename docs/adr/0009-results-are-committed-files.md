# 0009 — Results are committed files

Run records (JSON), results/leaderboard.csv, results/best.json and results/budget-ledger.csv are
committed and reviewed in PRs, so every number has a diff, a reviewer and a git SHA.

## Considered Options
- An MLflow server: another service to run and secure, and results outside review.
- Committed files (chosen).

## Consequences
- No MLflow server. Langfuse, if ever used, is for agent traces, not training runs.
- Checkpoints never go into git (the hook refuses files over 1 MB); they go to Releases.

## W&B and the result of record (#34)

Use an operator-supplied entity and the private project `r0`. Verify private
visibility in the authorized environment before any future sync. This change
buffers offline only. No credentials in configs, Git, notebooks or PRs. No
artifact uploads. Changing storage or retention requires a separate decision.
Use the full non-secret training config, summary metrics every ten steps and a
final partial window. Keep raw steps, targets, predictions and weights local.
The JSONL journal is authoritative even when SDK initialization or delivery
fails. Inspect tracking_failure events before treating a run as buffered.

A logical run uses one group (run_id). Each training attempt has its own
persisted attempt_id as SDK ID. The journal binds the generator source,
checkpoint manifest SHA-256, previous attempt and resumed step. Resume from
the last verified checkpoint creates a fresh attempt and retains the original
directory, including failed attempts. A missing finish event means the result
is unresolved. Never infer success from the existence of an SDK directory.

After reconciliation, add one result summary to that group for each record.
For example, with the #34 ledger fixture present and W&B installed, run

```bash
python3 scripts/run_check.py python scripts/track_result.py results/runs/fixture-34.json \
  --entity "$R0_ENTITY" --spool "$R0_SPOOL"
```

Use one durable spool per project outside Git. The stable ID is
`result-<attempt_id>`. Its summary.json binds the record SHA-256, attempt
key in results/leaderboard.csv and results/budget-ledger.csv, training attempt,
code, generator/task, seeds, config, protocol, prediction hash and released
checkpoint URL and digest. A failed result has only the ledger link. Find
the record by path, verify its digest and match both CSV rows by attempt.
Check the checkpoint asset separately. The dashboard cannot authorize spend
or select a checkpoint. Only summary metrics and references belong in W&B.

Directory creation claims an ID once. Keep summary.json and any failure.json
or partial SDK log. A buffered marker denotes local SDK completion only.
After interruption check the existing spool and destination ID before any
human-authorized sync. Never create a new spool to bypass a duplicate.
No automatic resubmission. An authorized operator must resolve an uncertain
delivery against the destination before retrying the original buffer.

See [offline fixture summary](../verification/issue34/offline-summary.json)
and [selected attempt events](../verification/issue34/attempts.json).
W&B 0.31.3 wrote offline run files. Interrupted and failed dispositions were
injected after one CPU step each to exercise recovery. Hosted sync, private
project settings and a real release asset remain unverified.
