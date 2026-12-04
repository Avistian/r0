# Finite joint observation qualification

The retained matrix exercises 202 declared cells across ten source families, ten
observation profiles and two frozen seeds, with two intentional invalid controls.
It is a selected-extreme composition packet, not an exhaustive Cartesian proof or
a training-quality claim. Runtime source is `7d0da51` (`03c2c74` plus #281/#282).

| Stage | Exact denominator/result |
| --- | --- |
| Declared cells | 202 |
| Predeclared profile incompatibilities | 8 |
| Proposed / transformation attempted | 194 / 194 |
| Transformed / committed | 192 / 192 |
| Invalid-domain / invalid-schema refusal | 1 / 1 |
| Queued / yielded / acknowledged | 192 / 192 / 192 |
| Explicit non-training skips / trained | 192 / 0 |
| Committed rows / query targets | 10,784 / 8,136 |
| Source acceptance | UNASSESSED; commit is not source scientific acceptance |

The eight exclusions are the regression-only constant-target transform applied to
classification source profiles. They are declared before proposing a task, with
`declared-regression-only-target-map` recorded for each cell. They do not reject
valid constant-class, weak, rare or disconnected draws. All supported weak/rare
regimes remain in the cohort; no difficulty filter or query-label selection runs.

## What the cells establish

Sources include linear regression, rare binary/multiclass, 128-feature weak signal
with only two context rows, polynomial, smooth, Fourier, direct forest, frozen
network and native softmax. Profiles include identity/affine, heavy-tail power
with Student noise and clipping, duplicate columns with block masks, ordinal bins
with self-dependent missingness, near-empty columns, MAR with outliers, counts
with blocks, noisy targets and constant regression targets. Controls and exact
source identities are retained; no unspecified paper distribution is inferred.

All 192 tasks match their saved archive, fresh offline generation and online
output exactly, including schema, mask, targets, scores, truth and split identity.
A completed-run resume attempts zero new tasks. Both failed controls preserve a
recoverable realized-source failure record. The online counters come from actual
single-worker yield/acknowledgement state, not a simulated trainer. The shared
clean task is cached once per source/seed for paired observations; repeated
independent offline and online executions are verification work, not new proposal
counts in the 194-candidate cohort.

There are 92 independently checked literal composition cases: elementwise affine
values, duplicated unmasked values, ordinal thresholds and constant targets.
The other **100 cells have composition oracle NOT_MEASURED**: exact transport,
validation, replay and existing primitive evidence are available, but this packet
does not independently rederive their complete random transformation law.

The initial query mutation probe assigned zero to query labels. A supplemental
non-vacuous probe then changed **every one of 8,136 query labels** (cyclic classes
or regression +123), preserved context labels, and found identical inputs in all
192 tasks. This is observation input invariance, not proof about arbitrary task
selection policies. Declared simulator target-dependent generation is a separate
contract; none of those stages is used by this probe.

The public agreement report considered 828 within-source/seed pairs: only four
were eligible/measured and 824 were ineligible, with reasons retained. Changed
input values, masks, types and undeclared legacy feature schemas prevent most
comparisons. Those pairs are not assigned artificial zero/perfect correlation.
The separate #279 common-input network response packet supplies 126 function
pairs (123 defined, three constant/undefined), rather than equating distinct
mechanism hashes with functional diversity.

## Counts, costs and displaced examples

[Summary](research/joint-observation-qualification/summary.json) retains requested
and realized shares by task, row and query-target denominator, family entropy,
concentration, phase clocks and per-family generation/save cost. Each case report
contains source/observed IDs, archive hash, scalar-check scope, masks/categories,
target dispersion and a clearly limited four-row/four-feature excerpt. Full
archives, all rows and intermediate inspection graphs remain in the raw export.
Fourteen fixed illustrative archives (all ten profiles plus typed/wide/forest/native
examples) and both complete failure-custody records are also committed under
`selected-archives/` and `failure-0200.json`/`failure-0201.json`. The full returned
Modal archive is committed as `research/gpu-generation-modal/gpu-evidence.tar.gz`.

Phase clocks are exclusive within each named call. Construction/generation of the
shared clean source is recorded separately in raw source-materialization records.
Offline generation/save includes its own construction/observation, while explicit
observation, validation, save and load clocks are separate repeated verification
calls. Do not sum these into a claimed production latency. CPU timings overlapped
other validation work and are not an uncontended throughput benchmark. Fitting is
not isolated by this packet; a missing fitting clock is not zero fitting cost.

The [mixture change](research/joint-observation-qualification/mixture-change.json)
replaces one linear and one polynomial task with two native-softmax tasks at an
equal eight-task budget. Exact displaced/added IDs and their measured costs are
retained. Effective family count changes from 4.0 to 4.757, while observed
construction-through-save time changes from 0.3133 to 0.3333 seconds. Under the
original time cap, the declared replacement order fits seven tasks (0.2945s),
not eight. This is a retrospective prefix-budget accounting example, not a
performance-optimized selection policy or a benefit result. Matched downstream
outcomes are **NOT_RUN**, owned by #36.

## Scale and external acceptance

The [candidate plan](research/joint-observation-qualification/scale-plan.json)
checks the existing V13 allocator at exactly 100,000,000 contiguous candidate IDs,
1,684 strata and 781,876 bounded shards. The last shard covers IDs 99,999,910 through
99,999,999. No candidate generation is performed by that planning check. Legacy
source-filter cells remain diagnostic until their context-only training binding
is selected; this is not blanket training approval of the V13 preset.

A literal tiny-fixture linear extrapolation is retained for arithmetic transparency:
about 7.13 million serial seconds and 2.62 TB of archives. It assumes this exact
small-table mix and unchanged overhead. It is **not** a production capacity estimate:
production concurrency scaling, realistic large-shape distribution, sustained 100M execution,
accepted-output count and production storage economics remain NOT_MEASURED.

A separate fixed CPU benchmark on final runtime `9ddfa4e` measures two families
(linear and degree-3 calibrated polynomial), three sizes (128×8, 1,024×32,
8,192×64), and one/two online workers. **12/12 cells and 48 deliveries pass**;
all six worker-count pairs have identical full task fingerprints and archive
reloads. Four IDs are fixed per cell, with fresh subprocesses, a 90-second cap,
64 MiB archive cap and no retries. Every acknowledgement is non-training.

[Measurements](research/joint-observation-qualification/cpu-sizes/measurements.csv)
retain generation/yield/ack time, separate save/load time, archive bytes and peak
process RSS, including three generation clocks and subprocess startup time in the
per-cell reports. At 8,192×64, generation rates are 72.4/80.8 tasks/s for linear
and 35.8/55.7 for polynomial at one/two workers. Smaller cells are slower with two
workers, so no universal parallel speedup is inferred. Each four-task large
archive occupies about 16.78 MB; peak process RSS ranges from 388.9 to 454.9 MiB
across the twelve cells. RSS includes interpreter/imports, all worker threads and
save/load. Generation rates exclude cold import and storage; end-to-end
construction/save rates and subprocess wall time are retained separately.

This is a finite four-ID benchmark on the actual local CPU, not a statistically
stable throughput distribution or coverage of every generator/shape. Its raw
archives and requests remain at `/tmp/issue30-cpu-size-benchmark`. Supported
bounded size/concurrency and storage are now **measured**; sustained production
100M throughput, cluster concurrency and full shape-distribution economics remain
unqualified. Run `benchmark.py --out /tmp/cpu-benchmark-new` via `run_check.py`
to reproduce without paid compute.

Actual bounded GPU parity is separately measured in #284: 22 T4 cases, explicit
CPU-only refusals, replay/archive/completed-run resume. Actual Colab runtime reset
and Drive durability remain **NOT_RUN**. An ephemeral Modal run does not close
that distinct external qualification requirement.

## Reproduction and retained history

Run these scripts from a checkout containing integrated source `03c2c74` and
inspection fixes #281/#282. This evidence-only PR does not bring those unrelated
runtime commits into its diff. The separate per-task supplemental replay requires
#285.

```sh
python scripts/run_check.py python scripts/qualify_joint_observations/run.py \
  --out /tmp/joint-observation-new
python scripts/run_check.py python scripts/qualify_joint_observations/query_probe.py \
  --raw /tmp/joint-observation-new --out /tmp/joint-query-probe.json
python scripts/run_check.py python scripts/qualify_joint_observations/summarize.py \
  --raw /tmp/joint-observation-new --out /tmp/joint-summary \
  --query-probe /tmp/joint-query-probe.json
```

Raw final output: `/tmp/issue30-joint-final`; raw first complete rejected verifier
preflight: `/tmp/issue30-joint-preflight3`. That preflight exposed a duplicate-map
oracle authoring error, an explicitly incompatible categorical forest fixture,
and missing forest/per-task inspection dispatch. Those records remain retained.
The final fixed-network matrix does not silently certify the per-task receipt
route: #285 authenticates it through the generation request inspection facade,
with its separate public tests and original-archive replay evidence.

Executed driver hashes are retained in `source.json`; the raw folder contains the
executed driver copies. The published runner improves the initially zero-valued
query mutation to the non-vacuous rule independently exercised by the supplemental
probe, and contains formatting-only assertion/lambda cleanup. No measurement was
rerolled to improve a result.
