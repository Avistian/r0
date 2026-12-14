# #367 Step 0c · Stage schedules and transitions

Each stage has its own `TrainingConfig`. The peak is `learning_rate`.
With `learning_rate_schedule="warmup-cosine"`, update 1 uses the peak
divided by `warmup_updates`. The last warmup update reaches the peak.
A half cosine then reaches `learning_rate * final_fraction` at
`max_steps`. Choose at least one warmup update and leave at least one
decay update. The default final fraction is 0.1. The default schedule
remains constant. The existing linear cooldown retains its own 10% floor.

[Stage split settings](../../../configs/training/stage_splits.toml)
give the inclusive context share intervals. Each fixed-size manifest
requests a uniform integer draw from the valid whole-row counts using
the existing addressed generator. The interval resolves into each
request, so replay uses the original bounds even if a preset changes.

| Stage | Context share | Example rows | Context counts |
| --- | ---: | ---: | ---: |
| A | 30–90% | 1,024 | 308–921 |
| B | 79–81% | 25,000 | 19,750–20,250 |
| C | 79–81% | 60,000 | 47,400–48,600 |

Omit `--stage` for the previous fixed split (`--context-fraction`,
default 0.8). Stage selection affects the split alone. Set the learning
rate, schedule, update count and row count explicitly.

## Two small CPU stages

Run from the repository root in an existing environment. This example
exercises the transition on small synthetic tables.

```bash
set -eu
export PYTHONPATH="$PWD/src:$PWD/scripts"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
work=$(mktemp -d)
for stage in A B; do
    rows=64
    peak=0.001
    load=()
    if [ "$stage" = B ]; then
        rows=128
        peak=0.0004
        load=(--only-load-model "$work/A")
    fi
    python scripts/configure_production_run.py --stage "$stage" \
        --out "$work/$stage.json" --rows "$rows" --features 2 \
        --datasets 3 --scale pilot --device cpu --learning-rate "$peak" \
        --learning-rate-schedule warmup-cosine --warmup-updates 2 --final-fraction 0.1
    python scripts/prepared_training.py prepare "$work/$stage.json" \
        --inventory "$work/$stage-data"
    python scripts/prepared_training.py train "$work/$stage.json" \
        --inventory "$work/$stage-data" --out "$work/$stage" "${load[@]}"
done
```

The Python equivalent is `Trainer.resume(checkpoint, out, only_load_model=True,
config=next_stage, source=fresh_source)`. Supply a new output directory
and stage source. The model architecture must match. Packing limits
for context and query counts may change. The new run records the
parent checkpoint hash and step in a `stage_initialized` trace event.
It starts with fresh optimizer, RNG, task source position and counters.
Use `--resume` with that stage's own checkpoint, output and inventory
to continue after interruption. A normal resume retains the execution
budget and optimizer state.

The example passed on CPU. The attempt traces recorded rates
`[0.0005, 0.001, 0.0001]` and `[0.0002, 0.0004, 0.00004]` respectively.
Stage B identified update 3 of stage A as its parent. GPU throughput
and learner quality are **NOT MEASURED**.
