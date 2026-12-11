# Production follow-up: local evidence

[U5a compact packing](u5a/README.md) records the direct trainer-input path,
exact tensor equivalence, paired CPU timings and current verification.

The latest [1,024 × 64 all-family timing table](performance/round4/census/README.md)
contains 48 completed regression draws at measured source `6fc38d0d`, with raw records and
CSV. The [fourth optimization round](performance/round4/README.md) separately
reports paired timings and exact-output checks. Neither qualifies maximum shapes
or A100 supply.

[Selected implementation checks](selected-checks/README.md),
[inventory audit](inventory-audit/README.md), and the
[Modal preparation guide](../../issue33-modal-a100.md) cover the current handoff.
A user attempt reached the CPU container but failed source-copy verification
before generation. After the archive fix, a user-run packet at `cecb4fc4` reported
successful CPU preparation and A100 smoke training on replay, compact and rolling
paths. It predates U5a and is only `SMOKE_ONLY`; full-download verification,
sustained supply and a measured startup disk recommendation remain pending.

The candidate catalog completed 48 families × regression/binary/multiclass = 144
local CPU cases, all training-eligible. These use **16 rows × 3 features**, seed
173 and task IDs 0/1/2. This is completion evidence for those explicit requests,
not boundary-domain qualification, target-machine throughput or distribution parity.

[Full per-family timing table](generation-times.csv) includes every family.
Times cover public requested-task generation, including its validation and
provenance work, and exclude interpreter startup. The host was shared with
implementation/static checks; use these descriptive timings to locate slow
families, not to size an A100 producer fleet or claim a speedup.

The first candidate raised construction/record budgets and bounded the network
hyperprior. Its I2 binary case exceeded a 60-second subprocess limit; that record
and its earlier regression result are retained in `earlier-i2/`. The second
candidate changes I2's declared node-count range from 2..32 to 2..8. All three I2
cases were rerun, then the remaining catalog completed. Other families' request
controls were unchanged between candidates. This domain change is **not** an
implementation speedup on the original I2 distribution.

The final per-case stdout, exit status and stderr are retained in `census/`.
Reproduce a case from the checkout with the declared environment:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src \
  python docs/verification/issue33-production/reproduce_family.py graph/source-i2 binary
```

The helper uses the public `production_family_components()` and
`generate_requested_task()` entrypoints. Use the same command with each family
name from the CSV and each task type. Do not equate this small-shape matrix with
the 1,024-row typed-I2 TabICLv2 comparison, or with the requested 60K envelope.
The latter needs separate measurements.

The small 144-case census predates the later categorical/record-cost optimizations.
Do not treat its timings as final throughput. New lossless transport measurements
are under `compact/`; the scoped record-cost fixture is under `performance/`.
