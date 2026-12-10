# Issue 33 verification

Core source is frozen through `2f0576a3`; the final packet started at
`037182bf197347092c8d27017231f24d7d574b3b`. The subsequent changes are notebook
formatting, the audit summary fields and authored verification documentation.
The base was fetched as `2fa5b4edf7e764af81e0caeadedd2c3d8916f6c3`.

## Executed delivery packet

Author-run local CPU packet: `/tmp/r0-issue33-final`.

```sh
UV_PROJECT_ENVIRONMENT=/home/avist/Projects/r0/.venv \
  python3 scripts/run_check.py python scripts/delivery_benchmark.py \
  --out /tmp/r0-issue33-final --seconds 300 --repetitions 3
python3 scripts/audit_delivery_packet.py /tmp/r0-issue33-final > \
  docs/verification/issue33/summary.json
```

Use a new output directory when reproducing. The 300-second CPU allowance is a
local verification limit; the user-started Colab packet uses the agreed 3,600
seconds. The full local packet completed in 160.270 seconds: 21 comparison cases,
5,376 consumed query targets, and recovery. The independent standard-library
calculation path checked 114 retained archives, raw event arithmetic, task content
and order across modes, and physical-versus-logical rollback counts. Its compact
output is [summary.json](summary.json), including source/report/manifest hashes.
“Independent” describes the calculation path: the implementation author ran it;
the initial two-axis review was static. The spec reviewer then performed a
separate raw-record calculation and copy-hash check; its exact reproduction
procedure is retained in [the review record](../../issue-33-review.md).

The local copy `/tmp/r0-issue33-final-copy` also passed the same audit. Copy/readback
took 3.911 supervised seconds. Its cumulative custody ledger charges 164.181 of
300 seconds, including the original run; restoring the packet does not reset that
allowance. This is local filesystem evidence, not hosted Drive durability.

Raw packets, worker logs and timings are local, untracked evidence. They are not
available in a fresh clone. The commands regenerate a new packet; they do not
promise to reproduce historical timing values. No GPU strategy recommendation is
made from CPU results.

## Larger workload compatibility

`/tmp/r0-issue33-large-cpu` exercised all eight larger-workload strata with
`LearnerConfig.colab()` on CPU, one pass, deterministic algorithms and one torch
thread. It completed eight optimizer updates and reconciled 184 query targets in
1.545 seconds. Reproduce through the public entry points:

```python
from pathlib import Path
import torch
from r0.modules.delivery import build_manifest, run_delivery_case
from r0.modules.model import LearnerConfig
from r0.modules.training import TrainingConfig

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
run_delivery_case(
    build_manifest(),
    TrainingConfig(model=LearnerConfig.colab(), tracking="disabled",
                   max_wall_seconds=60, max_memory_gib=8),
    Path("/tmp/r0-issue33-large-cpu-fresh"), passes=1,
)
```

This establishes CPU compatibility of the larger model/workload, not CUDA timing.

## Review and earlier failures

[Two-axis review](../../issue-33-review.md) retains the original REJECT and all six
resolved findings. A separate LRU regression caught eviction order being lost at
restart and passed after persistence was added.

Diagnostic packets `walkthrough-v1`, `walkthrough-v2` and `walkthrough-v3` under
`/tmp/r0-issue33-*` preceded final source freezing. They retained a storage-monitor
rename race and a JSON-whitespace identity mismatch. They are not qualifying
exact-source performance evidence. The final packet above uses canonical JSON
content and exact tensor bytes, with archive checksums retained separately.

## Repository checks

- `make check`: PASS; 4,225 passed, 1 skipped, 6 deselected (400.14 s).
- `make smoke`: PASS using the unchanged CI configuration with an output-only
  Make override to `/tmp/r0-issue33-smoke`, preserving the pre-existing
  `/tmp/r0-smoke`. It used 211 of 256 allowed physical updates and 11.536 seconds.
- `make eval-smoke`: command attempted with matching isolated output paths;
  unavailable because the existing CLI rejects `eval` as an invalid command.
  No evaluation metrics were produced and protected evaluation files were not edited.
- Exhaustive `make test-all TEST_JOBS=4`: PASS; 9,322 passed, 1 skipped. The
  repository receipt verifier confirmed all 9,323 cases executed exactly once
  across four shards. The longest shard took 2,352.92 seconds.
  [Compact receipt summary](exhaustive.json) retains counts and receipt hashes.

Controlled smoke overfit training loss (100 updates; not downstream acceptance):

| Task | Before | After |
| --- | ---: | ---: |
| Regression | 0.535580 | 0.018686 |
| Binary | 1.011965 | 0.000049709 |
| Multiclass | 1.799790 | 0.000078436 |

Logs: `/tmp/r0-issue33-make-check-final.log`, `/tmp/r0-issue33-smoke.log`,
`/tmp/r0-issue33-eval-smoke.log`, `/tmp/r0-issue33-exhaustive/`.

## Remaining evidence and publication

- Hosted CUDA measurement: NOT_RUN; user-started notebook provided.
- Hosted Drive/runtime-loss recovery: NOT_RUN.
- Monetary comparison and 100M-task production readiness: NOT_MEASURED.
- Publication and issue #33's commit-pinned Approved specification link: pending.
  The approved specification is committed locally; no branch publication was
  requested. Preserve the issue body when adding its link after publication.
