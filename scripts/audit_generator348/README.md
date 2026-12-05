# Local family audit runners

Use the existing verification environment from the repository root. These run
synthetic generation locally; they do not train models, download data or use cloud.
Output directories must be new, so historical evidence cannot be overwritten.

```sh
python3 scripts/run_check.py python scripts/audit_generator348/plan.py outputs/family-audit-new
python3 scripts/run_check.py python scripts/audit_generator348/run.py outputs/family-audit-new
python3 scripts/run_check.py python scripts/audit_generator348/supplement.py outputs/composition-audit-new
python3 scripts/run_check.py python scripts/audit_generator348/run.py outputs/composition-audit-new
python3 scripts/run_check.py python scripts/audit_generator348/inspect_saved.py outputs/family-audit-new outputs/family-traces-new.jsonl
```

The main runner freezes source hashes, a source snapshot and the schedule, then
applies per-job wall/CPU/address-space/output guards. Its 191-task schedule includes
two deliberate one-byte refusals. The supplement schedules 35 composition tasks.
Read every `jobs/*/events.jsonl` and `jobs.jsonl`: a finished subprocess can contain
recorded task errors. Refused draws are never silently retried or replaced.
`inspect_saved.py` inspects the first saved archive per job; it does not generate
new data or infer coverage for jobs with no saved archive.

Historical #348 CSV matrices, HTML task cards, full requests and execution records
remain local audit artifacts. The PR publishes the implementation, runners and a
compact repair evidence packet, not those historical bulk files.
