# Stage 1 offline CPU inventories

`scripts/mixture367/prepare_pool.py` prepares one block of one arm. The
`pilot-367-v1` recipes pin 4,096 rows, a 3,072-row context, a 1,024-row
query and up to 512 active features. The pilot has separate recipe identities
from #366. Its admission rates and predictive results remain unmeasured.

| Arm | Attempts | Delivered when ready | Reserved wide / narrow / masked / tail |
|---|---:|---|---|
| native | 1,200 | All accepted | None |
| history | 2,400 | 672 classification and 336 regression | 48 / 15 / 12 / 24 |
| revised-split | 1,200 | 654 classification and 354 regression | 9 / 3 / 3 / 6 |
| nine-wide | 1,200 | 654 classification and 354 regression | 9 / 3 / 3 / 6 |
| equal-weight | 1,152 | All accepted | None |

History preserves the 2,160 ordinary proposals from the weighted schedule,
120 wide and 120 shape supplements, the breadth transforms and the first
eight pinned synthetic panels per task. Graph classification switches to a
curved response below 0.10 routing skill. Wide selection cycles through
active width bands. Revised split and Nine-wide share 1,152 ordinary
proposals, 24 wide, 24 shaped, inventory-wide routing and all 56 panels per
task. Revised split reserves 1 masked and 3 tail classification proposals,
Nine-wide reserves 2 and 4. Each balances the remaining reservations with
regression. Equal-weight schedules 24 attempts from each of 48 r0 families.
Native uses the pinned official graph sampler and its own address range.

Routing fits on the first 2,048 context rows and scores the following 1,024.
Eligibility uses the full context for the out-of-bag ExtraTrees check. Shape
decisions, thresholds and ranking descriptors also use only context rows.
The upstream graph sampler can retry internally. The unit counted here is
one request to that sampler. The pilot never retries or substitutes a refused
request. The three ranked arms require a complete raw inventory and every
frozen delivery quota. Controls require at least one accepted classification
and one accepted regression table. A short aggregate pool must stop at
schedule assembly.

## Optional FP32 preparation

**PROPOSED** — add `--fp32` to a local `prepare_pool.py` command and use
a fresh output directory for Native, History, Nine-wide or Equal-weight.
Revised split remains available for historical replay only. Omitting the
flag preserves the original recipe hashes. With the flag, the receipt
records `pilot-367-fp32-v2` and a separate recipe hash. Keep these blocks
separate from the pinned training pools. The launch settings stay unchanged.

The optional profile requires FP32 upstream features and regression targets.
Class IDs remain integers. Equal-weight uses `TrainingMixture("control-fp32")`
and checks generated arrays before observation. The response functions use
FP32 noise, masks and context thresholds. Ranking verifies the frozen library
before converting the panels to FP32 for distances and selection. Trees take
FP32 numerical inputs and their predictions return to FP32 before scoring.
Scikit-learn can compute in double precision internally. The writer requires
lossless `compact-episode-fp32-v1` storage.

**NOT MEASURED** — full inventory yields, throughput and learner scores.
The random draws and ranking can change with precision, even at the same
source addresses.

## Local checks

With the existing r0 environment active, exercise all five plans, synthetic
selection and quota failures, and two small payloads with one recorded
source refusal. This test uses a three-request fixture and needs no archive.

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python -m pytest -q tests/generation/test_pools367.py
```

For an operator preparing a complete block, use the existing local #366
environment with the upstream dependencies including psutil and einops.
Set `UP` to the verified local checkout with `upstream.tar.gz` alongside it
and `LIB` to the pinned `split-library.bin`. Neither is downloaded. Set
`OUT` to a new directory and `BYTES` to the per-inventory byte allowance.
The command below creates an entire CPU block.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONPATH=src
python scripts/mixture367/prepare_pool.py --arm history --block 86 \
  --upstream "$UP" --library "$LIB" --out "$OUT" --storage-bytes "$BYTES"
```

Use blocks beginning at 86 beyond #366's paired audit. The ranked arms
share some source addresses at a given block. Different blocks have disjoint
addresses. Native omits `--library` and equal-weight omits both source flags.
Training seeds belong to the separate schedule and learner stages.

## Inspection

`receipt.json` records READY or HOLD, recipe, proposal, attempted, accepted,
refused and selected counts, total wall seconds, storage and the SHA-256 of
`ledger.jsonl`. A HOLD exits nonzero. Inspect its reason and the ledger
before scheduling. Unattempted proposals remain explicit if a cap or
provenance check stops preparation.

Each ledger line records the planned address, family, requested width, task
and shape. Completed draws include the operation, active width, source hash,
wall seconds and acceptance reason. The source hash covers the upstream
array bytes or, for equal-weight, the unchanged observed arrays. Accepted
payloads also record class count, task type, identity, size and digest.
Only selected payloads remain in `payloads/<identity>.npz`. Read each via
`r0.modules.delivery.read_compact_episode(path)` and check its digest against
the ledger before use.

The cap covers raw and compact NPZ bytes including staging. Metadata,
filesystem overhead and process memory require separate headroom. The
receipt reports peak NPZ bytes and retained payload bytes. Wall time
includes preparation and selection. No billing or training is performed.
