# CPU table supply for the frozen #367 sources

This is an opt-in producer for the TabICLv2 rank layout. The training commands
used in #426 remain available. Start with the [measurements](../../docs/verification/graph-supply/README.md)
and [raw profile protocol](../../docs/verification/graph-supply/method.md).

## Use the producer

Use a fresh Linux process, a CPU PyTorch environment with the pinned prior's
dependencies, a C compiler compatible with GCC and a writable temporary directory.
The two C kernels build in temporary directories during installation. There is
no download or network call in the local producer.

Set `UPSTREAM` to an existing checkout of the official TabICL source at
`0dbff3ec8fc68c123c87af77b0ea8b25cd2d23f3`. Its sibling file `upstream.tar.gz`
must have SHA-256 `468df4deffffb6f386d16915a989dee93acd9f3373262a5ddf6927ca59952831`.
The loader checks the hash and compares all prior Python files with the archive.
The same loader provides the prior for the parent experiment. It loads no inference
checkpoints. Run from the repository root with the selected environment on PATH.

```sh
export PYTHONPATH="$PWD/src:$PWD/scripts:$PWD/scripts/mixture366"
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

This example delivers one batch with generated labels. It records unsuccessful
proposals, including their addresses and reasons. For an independent draw
use a new offset and a fresh file. The offset identifies the first address
in both independent proposal streams. Give an exact replay a fresh file
while retaining the original offset and configuration.

```python
import json
import os
from pathlib import Path

import torch

from graph_supply import graph, stream

graph.install(Path(os.environ["UPSTREAM"]))
evidence = Path("docs/evidence/graph-supply")
evidence.mkdir(parents=True, exist_ok=True)
with (evidence / "attempts.jsonl").open("x") as log:

    def emit(row):
        print(json.dumps(row, allow_nan=False), file=log, flush=True)

    with stream.Live(
        4096,
        workers=6,
        batch_size=2,
        offset=50_000_000,
        emit=emit,
        memory=1700,
        proposal_timeout=210,
    ) as pool:
        pool.prime(2, timeout=180)
        batch = pool.batch(2, timeout=180)
        batch.check(2, 4096, 512)
        print(batch.values.shape, batch.support.shape, batch.labels.shape)
```

A batch contains one task head and can contain different class counts. Values
are model-ready float32 matrices. Support is int64 for classification and
normalized float32 for regression. The raw query labels are separate. A trained
or freshly initialized `TabICLv2` with `v2_layout=True` and the matching head
can consume these tensors directly.

```python
values = torch.from_numpy(batch.values).to(device)
support = torch.from_numpy(batch.support).to(device)
raw = model.forward_prepared_tables(values, support)
```

Only the loss reads `batch.labels`. Classification uses cross-entropy over all ten
logits. Regression uses quantile loss against labels normalized by each record's
`location` and `scale`. Preserve the #367 task-specific gradient divisor and
memory limits when choosing training microbatches. A supply batch at full width
does not establish accelerator-memory feasibility.

Without a bank argument `pool.batch` returns a copy. For overlapping consumption,
alternate `bank=0` and `bank=1`, then release each view before the next write to
that bank. A tensor copy to a device must have finished reading those pages at
reuse. `stream.clock` is the CPU demand experiment and implements fixed quotas.
Unconstrained calls to `batch` return the first compatible group. They do not
enforce the final finite-run quotas by themselves.

## Repeat the local checks

```sh
python -BP -m graph_supply.profile --upstream "$UPSTREAM" --workers 1 --repeat 4
python -BP -m graph_supply.parity --upstream "$UPSTREAM" --workers 1 \
    --repeat 4 --rows 4096 10000 10240 25000 60000
python -BP -m graph_supply.scheduled --upstream "$UPSTREAM" --workers 1
python -BP -m graph_supply.equal --repeats 2 --workers 1
python -BP -m graph_supply_audit.handoff --upstream "$UPSTREAM"
```

The handoff check runs one 4,096 × 512 binary example and one regression
example on a small CPU network. It compares all query outputs with the existing
`forward_tables` path and checks the raw query labels and regression scaling.

Use `python -BP -m graph_supply_audit.report --help` for offline packet checks.
The report reads existing measurement directories. It never submits jobs.
The separate Modal adapter requires explicit execution and a reservation ledger.
Its single-container cap, CPU limits and gross limit also apply to interruptions.

To print the prices of the proposed diagnostics locally, leave out
`--submit`. These commands do not read ledgers, launch jobs or reserve funds.

```sh
for stage in A B C; do
  python -BP -m graph_supply.modal_a100 --phase "schedule$stage" \
    --prior-ledger none --upstream none --out none
done
```

Each phase would test two adjacent windows on one A100 with 48 GiB of
host memory. A uses two fresh 10,000-table cycles to fit the receipt
limit. Its 51 producers apply the masks and the support screen. B and C
use the first two full windows of the proposed stage and the typed binary
quota with 16 and 12 producers, respectively. All three profiles request
the measured batch policy. They are timings from random initialization,
independent of the validation and recovery checks. Their prices and
planned workloads confer no training or spend approval.

## Build a three-stage input plan

Use [the CPU inventory](../../docs/verification/graph-supply/inventory.csv)
for the proposed 49,057,200 / 822,400 / 120,400 split. Use a fresh
destination under `docs/evidence/`. The planner draws dimensions and
assigns addresses without generating tables, fetching data or starting
a learner.

```sh
python -BP -m graph_supply_audit.curriculum \
  --inventory docs/verification/graph-supply/inventory.csv \
  --out docs/evidence/graph-supply/plan-1 --seed 3670001 \
  --recipe C128M6 --balanced --measured --screen --chain-width 3 --later-width 3
```

The same training cases are available from
[`Window.case`](curriculum.py) with `recipe="C128M6", balanced=True,
measured=True, screened=True`. The masked recipe applies to A. The
[optional support check](support_screen.py) excludes binary shortcuts
and two-level regression targets after ordinary admission in A. It reads
only the labeled prefix. A rejection releases the previous fit, records
the reason and requires another proposal for the same slot. Exclude
`--screen` for the masked control. The balance option
requires the typed binary minority share on the two graph-only stages.
The [measured batch option](measured_batches.py) uses the tested
first-block checkpoints at 4,096 × 256 and 4,096 × 512. Partial batches
retain their true dimensions. The historical defaults allow replay of the
earlier shape and generation decisions.

For a measured, balanced B window, a 128-page queue also dispatches
wide minority-constrained tasks first. The threshold is 96 columns.
Check the balance requirement against the owning window, since the
same slot number can mean something different in a later window.
This only affects work already admitted to the queue. It preserves
the group and page assignment, proposal order within each slot and
all filters. Record grants and delivery order for exact replay.
The [timing comparison](../../docs/verification/graph-supply/priority-cost.csv)
uses fixed proposal histories. It gives no credit toward measured MFU.

For a refill sensitivity test, set `--chain-width` to 6 or 12. This
changes the number of consecutive Stage A windows per worker pool.
It preserves the staging page limit, original window boundaries, optimizer
flushes and checkpoint cursors. The six-hour price model must still
accommodate the whole chain plus setup in one session. B and C retain
their own limit of three windows.

To check the first 120,000 positions on local CPUs, use the same pinned
upstream package and the corresponding plan. The runner checks the versions
in the plan and verifies the recorded outcomes for both regular and extra
attempts. It keeps only digests of the delivered tensors.

```sh
python -BP -m graph_supply_audit.soak \
  --windows docs/evidence/graph-supply/plan-1/windows.jsonl \
  --window-recipe C128M6 --measured --screen --upstream "$UPSTREAM" \
  --workers 5 --pages 96 --out docs/evidence/graph-supply/cpu-1
```

Use [a paired session](paired_session.py) for guarded training and pass
it to [the calibrated consumer](variable_gpu.py) as `session`. Its window
objects must be the same ones passed to the consumer. For a new run,
pass a separate stage folder and the isolated reviewer described in
[training validation](../../docs/verification/graph-supply/monitoring.md).
The older synthetic callback mode can reproduce diagnostics without a
campaign allocation. A full allocation requires the reviewer on entry,
recovery and transfer. For a campaign, pass the ordered rows for this stage from
`windows.jsonl` as `inventory` when creating or restoring the session.
Pass the same full `curriculum.Layout` as `layout` for all three stages.
Start B and C with the exact trainers returned by the paired transfer.
Changing the seed or even a later stage's table count invalidates the
handoff. For a short online diagnostic, explicitly set `partial=True`
and omit `layout`. These checkpoints cannot advance to another stage.
Pass the same approved replay to both `verify_series` and `consume`.
Use the first stage window's shape seed and allocation address
(`campaign.start(first)`) in both optimizer plans. The training cursor
counts completed tables **within the stage**. The consumer checks the
entire incoming chain against that cursor and the saved shape hashes
before the first update. Worker count and staging depth can change.
For each specialist, use `max(2, Inventory(rows).max_steps(head, target))` as
the optimizer limit, where `head` is the classification flag and
`target` is the accumulation size. Packing ready batches can change
the number of updates. The campaign schedule therefore advances by
consumed tables. Promotion requires the full inventory and a final
validation for each specialist.

Keep the feeder's proposal history and `events.jsonl` with the paired
checkpoints. The learner writes the order, hashes of prepared batches,
addresses and overflow grants before acknowledging a completed window.
Both resume and promotion check the saved journal prefix. For a committed
online window or chain, reconstruct the replay with
`stage_checkpoint.replay_inputs(root, series, inventory=rows)`. This
restores the latest committed order after any explicit rollback. The
offline CPU diagnostic binds its pre-existing input tape by digest.
The [stage safeguards](../../docs/verification/graph-supply/stability.md)
describe the restart checks. Performance-only trials exclude validation.
The [A100 qualification](../../docs/verification/graph-supply/qualification.md)
currently blocks a scale decision.
