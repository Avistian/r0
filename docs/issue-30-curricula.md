# Predetermined generation curricula

A `CurriculumPlan` is an ordered tuple of named `CurriculumPhase` records. Each
phase contains a complete `CoveragePlan` template, so it can change family weights,
rare-regime minimums, hierarchy, observation recipes, shapes and per-stratum shard
sizes. This implements predetermined generator-side curricula in M30-02. These
are explicit r0 schedules; no curriculum benefit or paper-specific training
schedule is implied.

Phase templates start at zero. The curriculum assigns consecutive, non-overlapping
global task ranges, beginning at its own `start`. Phase order contributes to the
canonical manifest identity. Within a phase, the coverage allocator keeps its
exact integer quotas and canonical stratum blocks. This is a deterministic quota
schedule, not categorical random sampling. Requested counts and shares are
available from `planned_curriculum`; they are not selection probabilities.

`curriculum_shard(plan, index)` addresses a single global shard without allocating
a per-task schedule. The complete curriculum admits at most 100 million proposed
source tasks, 128 phases and a 16 MiB canonical document. Existing per-template
fresh-source requirements, resource caps and coverage limits remain in effect.
The numerical 100M allocation check is not evidence of producing 100M datasets.

## Generate and resume

The example has two phases and eight tasks: linear/polynomial quotas change from
3/1 to 1/3. Its four shards are small CPU jobs:

```sh
r0 generate-curriculum --config configs/generation/curriculum-cpu.json --out curriculum-data --shard 0
r0 generate-curriculum --config configs/generation/curriculum-cpu.json --out curriculum-data --shard 1
r0 generate-curriculum --config configs/generation/curriculum-cpu.json --out curriculum-data --shard 2
r0 generate-curriculum --config configs/generation/curriculum-cpu.json --out curriculum-data --shard 3
r0 inspect-curriculum --config configs/generation/curriculum-cpu.json --out curriculum-data
```

Each generation command runs only its selected shard, using the existing guarded
coordinator. Repeat the same command and output directory after interruption;
completed archives are verified and skipped. Failures retain their original
phase and task IDs. No failed task is silently moved to an easier phase or replaced.
The Python `run_curriculum_shard` also exposes explicit `retry_failed` and worker
controls, retaining the underlying attempt history.

The root `curriculum-plan.json` binds all phase output directories. A changed
schedule is rejected at the same root, including changes to phase order. An
existing phase directory without a root manifest is rejected rather than silently
adopted. The child coverage manifests and run headers retain the concrete global
identity ranges. Archive layout is
`phases/0000/shards/00000000/groups/.../data-*.zip`; read completed receipts and
load their corresponding ZIPs with `generation.load_group`.

Files may be prepared out of phase order or on independent shards concurrently.
The intended logical curriculum order remains in the manifest; materialization
order is not evidence that a learner consumed tasks in that order. Training
consumption is explicitly `NOT_MEASURED` and depends on the #33 training path.
Inspecting a curriculum verifies saved archive integrity and request binding,
with committed, failed and pending counts per phase and in total. It does not
replay every numerical mechanism. Stop writers for a final multi-shard snapshot.

For Colab, put the output root on persistent mounted storage and retain the same
configuration and shard indices after restart. This uses the existing POSIX
coordinator locks; a mounted Drive alone does not establish reliable distributed
locking or provider durability. Actual hosted reset recovery remains untested.
Do not issue all 100M proposals in one unbounded notebook cell.

## Evidence and remaining policy scope

Public checks cover exact phase quotas and rare floors, final-shard random access
in a 100M plan, stable JSON identity, disjoint task IDs, out-of-order generation,
resume, changed-manifest rejection, unbound-output rejection, failed-task
accounting and CLI argument restrictions. Numeric reference cases use hand-counted
3:1 and 1:3 phase allocations. Evidence lives under gitignored
`docs/evidence/issue-30-curriculum/`.

Adaptive feedback, sampled mixture weights, cost-aware schedule optimization,
actual consumption order and downstream benefit remain separate requirements.
The fixed schedule never reads development outcomes or protected milestone data,
and does not use TabPFN predictions, probabilities or embeddings as signals.

## From the pinned Colab setup

The campaign notebook pins `c9bd39d20eb49ce976d5390fac56e936d962497f`, which
includes these APIs and commands. After its setup and persistent-output cells,
use a separate sibling output directory for a curriculum:

```python
CURRICULUM_OUTPUT = OUTPUT.parent / "curriculum-demo-c9bd39d"
subprocess.run(
    [
        str(REPO / ".venv/bin/r0"),
        "generate-curriculum",
        "--config",
        str(REPO / "configs/generation/curriculum-cpu.json"),
        "--out",
        str(CURRICULUM_OUTPUT),
        "--shard",
        "0",
    ],
    cwd=REPO,
    check=True,
)
```

Repeat for shard indices 1–3, then use `inspect-curriculum` with the same config
and output path and without `--shard`. Preserve that path on reconnect. This
example is a separate small curriculum, not an implicit change to any existing
campaign's mixture or sealed output directory.
