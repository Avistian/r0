# Issue 33: real-training readiness and closure

Current integration, 2026-12-11: the [fourth optimization round](verification/issue33-production/performance/round4/README.md)
improves the primary typed-I2 median by 5.3% with exact outputs, but misses the
subsecond goal and has mixed catalog results. The [optional official source](official-tabicl-source.md),
inventory audit, and [offline Modal runner](issue33-modal-a100.md) are implemented.
Earlier selected-source validation is recorded in the
[historical verification packet](verification/issue33-production/selected-checks/README.md).
The newer U5a packet below records validation of the current runtime.
Sustained A100 qualification and measured startup datasets/GiB remain pending.
Native-source production Manifest/rolling integration remains unsupported.
[U5a compact packing](verification/issue33-production/u5a/README.md) is now
implemented and verified: 13.7× continuous and 8.6× mixed-fixture improvements;
the 5 ms median target remains unmet on the measured host. The first user Modal
attempt reached CPU execution but failed source-copy verification before generation.
After the archive fix, a user-run `cecb4fc4` packet reported **COMPLETED / SMOKE_ONLY**:
CPU preparation and A100 replay/compact/rolling training passed, with only two
measured updates per path. This packet predates U5a. The
[sanitized receipt](verification/issue33-modal-source-transport/hosted-smoke.json)
does not replace full downloaded-artifact verification or sustained measurements.
The later medium smoke at `6a1b8156` passed with U5a; its 77 CPU and 123 GPU
snapshot files passed independent local hash verification. Sustained launch is
[blocked pending revised complete-schedule sizing](issue33-sustained-candidate-blocked.md).
No runtime repair or measured storage recommendation is implied by these smoke passes.
The new [CPU calibration candidate](issue33-cpu-calibration.md) retains 96 task
positions, seed 33, four families and 4,096 × 64 shapes. Its explicit
[bounded activation law](issue33-bounded-activation-law.md) changes selected
primitive functions while preserving the original profile. Local original task
index 27 overflowed; its bounded counterpart passed. The first bounded attempt
stopped at index 35 on aggregate resource admission. The bounded profile now
explicitly requests 16 GiB per I2 producer; the original 8 GiB cap is unchanged.
The full local preparation rerun passed for all 96 tasks, including saved-archive
reload and request matching. Hosted CPU preparation passed, with 317 downloaded files hash-verified; PR #357
is merged to main. [Parallel A100 scaling](issue33-a100-calibration.md) is the next
protocol. Sustained qualification and measured disk recommendations remain pending. Any later run
requires a fresh bounded-profile packet; existing packets do not change automatically.
The historical audit below is a snapshot, not a claim that later work is absent.

Read-only audit of `126f9849`, 2026-12-11. No GPU execution or CPU benchmark was
performed for this audit. Later implementation and measurement results must be
linked separately; this document does not qualify those results in advance.

The finite preparation/training machinery exists. Current evidence does **not**
yet supply a measured A100 startup-dataset count or disk recommendation. The
[qualification runbook](issue33-a100-qualification.md) explicitly requires that
measured recommendation, review and delivery to `main` before closing #33.

## Local engineering and handoff

| Item | Current state and completion action |
| --- | --- |
| Finite prepared training | Implemented through `configure_production_run.py`, `prepared_training.py prepare/compact/train`, verified archives, compact episodes and acknowledged learner updates. Freeze the final source, manifest, model, batch and budgets before creating the final inventory. |
| Rolling production | Implemented with bounded disk, startup verification, checkpoint-gated reclamation and restore. The new parallel-production branch adds persistent spawned producers to this executor. Its dedicated scaling protocol must measure actual concurrent writer rates; separate supply-benchmark rates alone do not qualify this executor. |
| Supply/storage arithmetic | `plan_production_supply.py` compares live, buffered and upfront finite segments. Inputs remain explicit scenario assumptions until backed by matched target measurements. No additional universal disk-size formula is missing. |
| Final optimization delivery | Finish the ongoing exact-output timing comparison, retain all failed attempts, integrate reviewed candidates and run final repository checks. Earlier small-census timings and source identities are historical evidence. |
| Native TabICLv2 option | A pinned native source adapter is being implemented separately. Before advertising it as a training option, verify its actual public source integration, dependency/source identity, task custody, finite preparation and recovery. The existing native timing harness alone is not that adapter. |
| Selected production workload | Author the actual finite family/shape schedule inside documented family domains, then prepare every scheduled identity on CPU. Keep failures visible and fail that preparation; do not silently replace or retry tasks. The 144-case 16×3 catalog census is insufficient to qualify larger shapes. |
| Classification suitability | Audit declared classes and observed labels in context/query splits for the selected finite inventory. If full split coverage is a requirement, treat gaps as a failed qualification rather than quietly resampling them. Any new acceptance/filtering policy needs its own declared version and retained attempts. |

No additional generic runtime blocker was identified by this read-only audit for
a fully verified finite prepared inventory. That is narrower than all-family,
all-shape, arbitrary-model or 100M-task training readiness. The current carrier
supports the requested 60K-row envelope, but exact GP, fitted populations and
some observation/typed-batch routes retain smaller explicit domains; see the
[domain audit](issue33-production-domain-audit.md), including its final section
recording already-completed causal-budget and composition repairs.

## What the five I2 errors and two label gaps mean

The retained [matched-I2 comparison](verification/issue33-tabicl-reference/README.md)
uses a deliberately broader, different assembly from the production catalog:

| Property | Matched comparison | Production `graph/source-i2` |
| --- | --- | --- |
| Public source | `sample_i2_typed_batch` + `generate_task` | `generate_requested_task` through the catalog |
| Graph law | 2..32 nodes | Explicitly adapted 2..8 nodes |
| Assembly | Typed converters, accepted upstream categorical schema, TabICLv2 parent catalog, rows-sized calibration | Numerical `I2GeometryRequest` assembly |
| Retained workload | 1,024 rows × 64 requested features, seeds 173..182 | Historical 16 rows × 3 features, three task types |

The relaxed comparison retained five admission errors: regression seeds **173,
175**, and classification seeds **173, 174, 177**. All report
`typed batch retained population exceeds aggregate budget`. The guard in
`priors/lib/typed_batch_materialization.py` reserves full-pass states, categorical
scores and replay copies using rows, latent widths and categorical cardinalities.

Classification seed **175** returned only class 0 in both splits; seed **178**
returned both labels overall but only class 0 in context. The partial r0 assembly
did not include upstream's complete dataset filter/class-split repair.

These observations block claiming complete acceptance-pipeline parity for that
comparison. They are **not direct production-catalog failure evidence**, because
the requests and assemblies differ. Conversely, the smaller catalog census does
not establish that the intended production schedule is free of failures or label
gaps. Do not erase either cohort or describe the broader failures as fixed merely
because a different production request succeeds.

Safe follow-up:

1. Retain the five failed identities and two coverage outcomes in all comparison
   summaries, including attempted cost. Keep matched timing cohorts unchanged.
2. Qualify the exact production schedule separately on CPU, recording per-family
   generation, admission, bytes, class coverage and every scheduled identity.
3. If broader typed-I2 is required for training, audit retained allocations and
   lifetime/alias accounting at the five failing cases before revising a budget.
   Observed RSS below an estimate is not by itself proof that the guard is wrong.
   Do not delete guards, shrink graphs or replace failed seeds to obtain a pass.
4. Treat the native adapter's complete upstream acceptance behavior as a
   separately identified source. Extending r0's partial assembly to reproduce
   that behavior is distinct work with its own distribution and replay evidence.

## A100 measurements still required

On the actual A100 80GB-class allocation, measure the frozen model and intended
workload together: CUDA/Flash Attention/BF16 execution, memory headroom, dataset
batch choice, resident consumption, simultaneous fresh production, and the actual
prepared or rolling read/write/decode path. Retain checkpoint/recovery evidence,
host RAM, file bounds, warmup/startup, transfers and actual quoted prices.

The example eight-dataset packet is a short fit/custody check. Prepared-supply
measurement excludes two initial updates and requires at least eight measured
updates over 60 seconds. A sustained finite packet therefore needs at least ten
complete optimizer batches and enough work to meet the duration rule; choose it
before running rather than relabeling insufficient evidence afterward.

Only then populate the planner with conservative production/consumption rates,
stored and decoded byte bounds, the finite segment size, stall reserve, batch
granularity, checkpoint/journal retention and prices. The final recommendation
must state initial dataset count, initial/peak GiB, preparation time, expected
allocation cost and the evidence identities. A permanent producer deficit needs
a finite-duration head start or upfront preparation; deeper prefetch alone does
not solve it. A slow reader cannot be repaired by storing more datasets.

Until rolling throughput is measured, fully prepared finite segments provide the
explicit reference execution path. CPU preparation runs before GPU rental; merely
disabling CUDA on a rented GPU does not avoid allocation costs.

## Separate research and expansion

Whole-prior distribution equivalence, class/shape curriculum design, downstream
predictive quality, comparison with complete open-source training recipes, and
100M-task learning benefit are separate research. Extending every family and
observation path to 60K×256 is separate versioned-domain work, not implied by the
overall carrier envelope. These should not be hidden as completed #33 results,
nor should they prevent a scoped delivery recommendation for an actually
qualified finite workload.

## Finite inventory audit before target execution

The existing preparation receipt already accounts for every unique scheduled
request, expected archive/receipt hashes and counts. A separate public
`audit_prepared_inventory` report adds ordered task/episode identity and observed
context/query counts for every declared classification label. Regression has no
class coverage requirement. Missing classes are reported as `OBSERVED_GAPS`;
this is evidence for the declared learner contract, not automatic acceptance,
filtering, rejection, or resampling. No audit changes the scheduled workload.
The report also lists archives not referenced by the finite manifest.

After preparing with the frozen source/configuration, run:

```bash
PYTHONPATH=src python scripts/prepared_training.py audit run.json \
  --inventory /data/segment --out /data/reports/segment-label-audit.json
```

The report must be a fresh file outside the immutable inventory. The audit loads
and verifies saved tasks without generating replacements, writing delivery
history, or acknowledging updates. It costs CPU verification time and is not a
GPU throughput measurement. A missing/corrupt task or incompatible identity
still fails verification. All tasks, including observed class gaps, remain in
the schedule; assess the chosen learner's documented contract explicitly.

For sustained supply measurements, predeclare enough tasks using measured
resident dataset consumption for the selected learner, shape mixture and batch:
allow two warmup batches, at least eight measured batches and at least sixty
measured seconds, with a conservative reserve for variation. Round the finite
count up to complete batches and set `max_steps = datasets / batch_datasets`.
The eight-dataset smoke packet cannot establish this. Ten batches is only a
minimum count: no guessed fixed count guarantees sixty seconds. If the measured
segment is too short, retain its insufficient-evidence outcome and prepare a
new explicitly identified longer segment. Account for all preparation and
startup time when computing total allocation cost.
