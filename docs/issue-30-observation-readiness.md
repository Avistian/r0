# Cross-family observation readiness witness

This verifier exercises real public requests through generation, persisted archives,
resume, source restoration and the online stream. It provides bounded executable
composition evidence before scaling, **not assurance that every generator is
correct**. Source distribution fidelity, base-generator numerical oracles and useful
difficulty are separate proof obligations. No training update is performed.

## Executed cells and independent checks

The retained [matrix](examples/observation-readiness/matrix.csv) has **62 passing
cells** at production baseline `4a5083c`. The [summary](examples/observation-readiness/summary.json)
binds the verifier and input configs with SHA256. Per-cell JSON keeps source config,
seed, emitted recipe version, numerical residuals, request/archive identity,
phase-group timings and an eight-row numeric excerpt. Full arrays are checked;
the excerpt is explicitly not a complete raw dataset. Rerunning writes full local
archives as well as the reports.

| Cells | Inputs | Numerical proof | Other executed proof |
| --- | --- | --- | --- |
| 54 | Linear regression/binary, polynomial, smooth, Fourier, exact-GP, composite, dual-target multiclass, per-task Xavier network; two seeds; three observation profiles | Scalar affine equation; support-only population mean/std after affine; MCAR probability and conditional PCG64 draw equation | Exact source restoration, saved/online tensors and records, resume adds no tasks, nonfinite source refusal, query-label invariance |
| 8 | Existing sampled-observation, simulator-MNAR, sampled-simulator-MNAR and ordered-observation configs; two seeds | NOT_MEASURED: configured laws need their own independent oracle | Archive/source restoration, saved/online identity, resume and nonfinite refusal |

All four public observation request classes are exercised. The three authored
profiles act only on column zero. The affine map is `-2*x + 3`; ordered support
normalization uses context rows only, population standard deviation and floor
`1e-8`; MCAR uses probability `0.25`. The independent oracle does not call production
measurement, moment or mask functions. Its MCAR check is conditional on the
retained initial RNG state; it does not prove the seed-to-state derivation.
Counterfactual tests corrupt emitted affine values and mask probabilities and
confirm the verifier rejects them. A separate refusal checks NaN parameters.

The query-label mutation probe applies only to the three authored profiles.
Configured generative target drivers/noise are not silently reinterpreted as
query-independent preprocessing. They retain NOT_MEASURED for this probe.
Valid weak/rare tasks are never filtered by this verifier. Source task types and
original context/query geometry remain those of the declared configurations.

## Coverage limits that remain actionable

The public `Recipe` union expands through PEP 695 aliases to **73 concrete types**.
This packet directly requests eight types. Its explicit remaining-type list is a
**direct-request coverage list**, not a count of distinct missing generators:
construction envelopes can materialize additional emitted types (the Xavier
config uses a linear placeholder and emits a network recipe). The emitted recipe
version is retained separately. The registry check rejects unknown alias forms
and includes a regression test for nested aliases.

Calibrated population/query/intervention, GP-column/root lifecycle, native/vector,
tree and other envelope types still require their own direct witnesses. Existing
family evidence may cover some of them; this script does not infer a pass from a
path or family name. The 54 observation oracles do not verify the base MLP, GP,
Fourier, composite or tree mathematics. Those family oracles must be supplied by
#28/#29. Context-only useful-difficulty response remains NOT_MEASURED here; neither
transport equality nor schema validation establishes that a task is learnable.

Phase timings measure grouped operations (including persistence/validation or
online production), not isolated backend fitting versus observation cost. CPU
measurements are for these finite requests; GPU/hosted/100M throughput remains
NOT_RUN. Online acknowledgements use `used_for_training=False`, and checkpoint
resume is checked exhausted with zero trained tasks. This does not certify
optimizer/checkpoint integration or production queue consumption.

## Reproduction

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python scripts/run_check.py python scripts/verify_observation_readiness/run.py \
  --out /tmp/observation-readiness
```

Use a new output directory to measure fresh persistence. The runner exits nonzero
on any failed cell, keeps error records and never upgrades unknown proof dimensions
to PASS. Initial authoring caught an invalid classification fixture (nonzero
regression noise) and a shallow alias-enumeration mistake; both were corrected
before retaining the 62-cell result. Final acceptance for the full generator
portfolio remains pending.
