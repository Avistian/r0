# Prepared inventory audit: actual CLI execution

Source `8a84b549` completed configuration, preparation, read-only label auditing,
compact export and training on four scheduled binary tasks: alternating
`analytic/linear` and `graph/lin`, 32 rows × 4 features, two datasets per update.
The audit accounted for all four ordered identities, found no unreferenced
archives and observed both declared labels in both splits of every task.

The compact learner completed two updates and four tasks. Its prepared-supply
status is correctly **INSUFFICIENT_EVIDENCE**, with zero measured updates after
warmup. This verifies the actual CLI path, not sustained throughput, target
hardware, maximum shape support or a selected production curriculum. Other
checks ran concurrently; retained durations are not performance comparisons.

Retained: [configuration](run.json), [preparation](prepared.json),
[audit](audit.json), [compact export](compact.json), [training](training.json).
The source and learner fingerprints are in these receipts. Raw archives and
checkpoints remain in the local paths printed below; the committed reports alone
are not a complete transferable training inventory.

Reproduce on the frozen source in the documented existing environment with fresh
paths. Source fingerprints will intentionally differ after runtime edits.

```bash
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/configure_production_run.py \
  --out /tmp/r0-final-inventory-run.json --device cpu --scale pilot \
  --families analytic/linear graph/lin --task binary --rows 32 --features 4 \
  --datasets 4 --batch-datasets 2 --host-memory-gib 2 --storage-gib 1 --seconds 120
python scripts/prepared_training.py prepare /tmp/r0-final-inventory-run.json \
  --inventory /tmp/r0-final-inventory-replay
python scripts/prepared_training.py audit /tmp/r0-final-inventory-run.json \
  --inventory /tmp/r0-final-inventory-replay --out /tmp/r0-final-inventory-audit.json
python scripts/prepared_training.py compact /tmp/r0-final-inventory-run.json \
  --inventory /tmp/r0-final-inventory-compact --replay /tmp/r0-final-inventory-replay
python scripts/prepared_training.py train /tmp/r0-final-inventory-run.json \
  --inventory /tmp/r0-final-inventory-compact --out /tmp/r0-final-inventory-training
```

The audit reports observed class gaps without rejecting or replacing tasks.
Public tests separately exercise an intentionally missing-class inventory,
corruption and identity mismatches, and byte-for-byte inventory immutability.
