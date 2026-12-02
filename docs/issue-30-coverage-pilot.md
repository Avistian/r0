# Finite saved-pilot coverage and diversity

`inspect_coverage_pilot(plan, output, shards, max_tasks=256, max_bytes=67108864)`
reads all committed tasks from explicitly selected local coverage shards. It
combines existing request-bound admission/commit/acceptance/failure accounting,
observed joint property cells, near duplicates and aligned task agreement. It
never chooses tasks from label values or alters construction, filtering or policy.

The joint cells count declared stratum tags together with observed task type,
rows, features, context/query sizes, feature kinds, class vocabulary size and
missing-cell count. These are finite observations, not proof of all compatible
compositions or population coverage. Declared tags remain distinguishable from
observed properties. Retained source-acceptance states are not promoted merely
because archives load or a task contributes to a cell.

Shared locks on every existing selected shard span inspection and loading; an
active writer is refused. Initially missing shards retain requested/pending
denominators and are never reopened during that audit, even if a writer creates
them after the initial snapshot.
The report applies only to these selected shards, not the whole campaign.
Requested slots are capped before inspection (even if some remain pending).
On-disk files and expanded ZIP members are capped before materialization. Local
NPZ members must be uncompressed as emitted by the runner. This consumes trusted
local output, not arbitrary uploaded ZIPs. Caps are conservative estimates, not
process-RSS limits; caller-owned objects and Python bookkeeping are excluded.
No silent truncation occurs: select smaller shards or explicitly raise the cap.

The wall-clock `audit_seconds` measures this read/report operation only. Generation
phase costs, equal-compute comparisons, queue/consumption counts and downstream
benefit remain NOT_MEASURED. In particular, committed archives do not prove that
training consumed the tasks. Use a training-side receipt for that later claim.

Run against a stopped local pilot:

```sh
python scripts/run_check.py python scripts/coverage_pilot_report.py \
  /path/to/coverage-output --shards 0 1 --max-tasks 64
```

The retained example under `docs/examples/coverage-pilot/` is a real two-task CPU
linear generation run: the plan and report are kept, archives are ephemeral.
It is an authored smoke case, not a paper-distribution, useful-difficulty or
scale qualification. Independent generated rows need not be eligible for target
agreement. Zero eligible pairs is reported without inferring function diversity.

The retained `runner-summary.json` reports the real runner's aggregate generation
time, process peak RSS and environment for this two-task case. It does not measure
separate fitting/observation/serialization phases or steady-state throughput.
Reproduce from the retained plan with the public runner, then invoke the report:

```python
from pathlib import Path
from r0.modules import generation as g

plan = g.coverage_plan_from_json(Path("docs/examples/coverage-pilot/plan.json").read_text())
g.run_coverage_shard(plan, 0, Path("/tmp/r0-coverage-pilot"))
```
