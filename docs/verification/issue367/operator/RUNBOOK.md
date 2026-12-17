# Piotr’s #367 pilot

Use [commands.sh](commands.sh) as the single ordered command list.
Start in the repository root with the project virtual environment active.
Use a private Bash shell with tracing and session recording off.
Source the file, then remove the leading comment on **one call at a time**
in the terminal. Stop on any error. Sourcing only defines paths and helpers.
The project scripts need Python on PATH. The operator also needs the
Modal CLI and SDK, plus OpenML and Parquet support for staging.
Keep tokens out of files and command history.

## Review before launch

**MEASURED** at main `6731efad`, #402–406, #408 and #411 were merged.
#412, #413 and #409 merged cleanly in local trials. #410 conflicted in
`production_components.py`. A trial with #413 also conflicted in
`fitted_population_fit.py`, `fitted_population_plan.py`,
`fitted_tree_records.py`, `mitra_output.py`, `mitra_population.py`
and `mitra_recipe.py`.

**PROPOSED** review #412, #413, #409 and finally #410. Check the latest
GitHub base and CI after every merge. Piotr can use **Update branch** on
a clean branch when needed, then wait for fresh checks. Resolve #410 once
against the resulting main and review both versions of the generator
contracts. Never resolve a conflict by discarding a prior version.
Review the operator, panel staging, brakes and wrapper drafts separately.
Use a clean merged checkout for execution. The wrapper archives HEAD.

## Inputs and approvals

**MEASURED** as supplied by Piotr, Revised split shares 9,879 of 10,000
tables with Nine-wide. Keep the historical publication for audit only.
The funded arms are Native, History, Nine-wide and Equal-weight.
Set POOLS before sourcing if the retained S1 tree lives outside
`outputs/issue367-pilot/s1`. WORK must be fresh and on the same filesystem
as the original inventory blocks for S2 hard links. TABLES names a private
directory for the 48 development datasets. Keep #25 frozen.

**PROPOSED** follow the panel staging and brake instructions before
a GPU run. See the staging guide in the panel draft and the public CLI
references in the brakes draft. Only Piotr fetches tables, creates cloud
resources, sets the workspace budget, stops the drill and approves spend.
Export I_APPROVED_PAID_RUN=yes only for approved calls. The wrapper
requires MODAL_TOKEN_ID and MODAL_TOKEN_SECRET from the scoped service user.
For S1 also export I_APPROVED_ARM_RUNS=yes after reviewing the probe.
S2 additionally requires I_APPROVED_S2=yes and a separate approval reference.
Unset approvals after use. Never retry a failed submission automatically.

## Waiting for results

The wrapper submits one call and records its ID in `call.json` next to
`app.json`. Keep the wrapper running. It polls that call in 15-second
intervals. A transient connection failure prints `stage=result connection_lost`
and retries only the result read with bounded backoff. The local wait limit
covers startup, the worker timeout and 60 seconds of grace. It does not
extend the worker lease. If the client exits without a manifest, check the
app and retained evidence before considering any new run. The worker's
terminal state and actual cost may still be unknown.

Training proceeds from `pilot_open` without a full-volume scan. Each
payload is checked during prefetch. Use the separate packing audit to
check all files before a launch.

## Read the evidence

**PROPOSED** use batch four for the 200-update native probe. The optional
batch-eight diagnostic needs separate pricing and cannot replace this probe.
Read the Modal progress log every ten updates. Inspect the downloaded
`mfu.jsonl` for compute-only results and `measurement.json` for training.
The wrapper uses eager execution and activation checkpointing for up to
eight compute cases. At each row count it stops increasing the batch after
an OOM or a peak allocation of at least 64 GiB. Look for first forward and
backward times during warmup. Memory logs show live allocations, allocator
reservations and peak allocations in GiB. Training reports them at the
first update and each progress interval.
Keep them separate from standalone compiled results. The 180-second sweep
deadline starts at worker entry. Setup consumes part of that allowance.
On `stage=benchmark timeout` the worker keeps any partial `mfu.jsonl` and
continues to training. Other benchmark errors stop the run. Use
`read_probe_gate.py` with `measurement.json` even if the sweep timed out.
The probe and all full arms log `stage=training eager`. The worker image
pins `TRITON_DEFAULT_FP_FUSION=1` to preserve the Triton 3.9 default.
Before the first update, expect `loss=pending` with GPU memory, process-tree
host RSS and its limit. A heartbeat reports the current update during long
waits at 15-second intervals. After update one, expect `first_update` timing,
loss, gradient norm, learning rate and throughput. These early metrics are
per update. Regular `pilot_progress` lines still summarize ten updates.
The 2,100-second probe worker cap
still includes 1,800 seconds for training and 120 seconds of headroom for
pilot startup and saving evidence.

Require at least 3 tables/s, reader wait below 0.05 and peak below 64 GiB.
Report MFU even below 30%. Piotr waived that floor only for #367.
The first 800 native tables cover at most 64 active features. They cannot
establish wide-table memory safety. See the [packing note](pack-on-training-thread.md).

**MODELED** remaining allowance per S1 arm is (USD 65 minus observed probe
cost) divided by four, before other spending. The decision estimate uses
the measured timer, operator hourly rate and extra costs. The wrapper
also reserves its full lease. Check both estimates against actual remaining
budget including drill, storage, transfer, diagnostics and failed attempts.
Keep the reservation ledger across launches. Never reset it to obtain a retry.

**MEASURED** cost inputs must come from the provider. Use decimal USD
without currency signs, a non-secret reference and UTC time ending in Z.
For each attempt enter space-separated generation, rejects, training,
validation, storage and transfer charges. Enter zero only for confirmed
zero. Include attributable setup and compute-only costs in the run total.
If amounts or attribution are missing, stop. The local accounting records
leave settlement and unavailable usage counters UNKNOWN. If a failed
attempt is absent from the returned traces, reconcile it separately before
proceeding. Preserve original evidence. The helpers refuse overwrites.
If a cost prompt fails before ledger creation, rerun operator_packet.py
with the same arguments from record_cost and the retained receipt.

**PROPOSED** run S1 at seed 36701 and score initialization and all four trained
checkpoints locally. Compare `score-0.json` with each trained result on
the same datasets. The scorer retains incomplete panels and continues
through the series, then returns failure if any report is incomplete.
Only the final checkpoint enters the [decision](../decision.md).
Review HOLD reasons. S2 uses seed 36702, the entire requested tie band,
the existing pinned source inventories and a new audited schedule.
The separate ceiling must fit inside the remaining USD 65 aggregate cap.
Confirm actual spend and unused S2 approval before each submission.
Never select a winner from a partial tie band.

**NOT MEASURED** live permissions, billing, kill-switch behavior, remote
integrity, device throughput, memory use, real scores and the winning mix.
