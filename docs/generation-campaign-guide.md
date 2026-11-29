# Generate, persist and resume a dataset campaign

Use [generation-campaign.ipynb](../notebooks/generation-campaign.ipynb) for headless
CPU generation. The notebook pins generator source to
`e48362731ce5d9fbe26b8511158d30a0e2672ed0` and installs that checkout's `uv.lock`
with Python 3.12 in a separate environment. Data cells invoke that environment,
not the notebook kernel's packages. It includes [warm-up generators](issue-28-warmup-datasets.md),
[resumable curricula](issue-30-curricula.md) and
[sampled GP interventions](issue-28-gp-sampled-policies.md).
The default `broad-with-edge-noise` selects V9: 1,376 cells/2,752 attempts.
V1–V8 remain selectable, including V6's `broad-with-frequencies` (372 cells/744 attempts).
V5 remains selectable as `broad-with-batch` (244 cells/488 attempts); see its
[actual-row contract](issue-30-batch-campaign.md). V6’s 128 added cells have a local
256-dataset pilot, exact-content audit and semantic balance report; see the
[frequency campaign measurements](issue-30-frequency-campaign.md). The full
372-cell combined pilot has not been rerun. Valid single-class and absent-class
outcomes remain in the data; this is not an automatic quality filter.

The pin also provides standalone CLI configurations for
[count observations](issue-30-count-observations.md),
[bounded/heavy-tailed maps](issue-30-marginal-observations.md),
[support-only preprocessing](issue-30-support-moments.md),
[exponential measurement noise](issue-30-exponential-noise.md),
[observed-support imputation](issue-30-imputation.md),
[support-fitted target normalization](issue-30-support-targets.md),
[target mixtures](issue-30-target-mixtures.md),
[query covariate shifts](issue-30-query-shifts.md), and
[shared latent confounding](issue-30-latent-confounding.md). These newer
observation combinations are not implicitly added to V9's quotas. Include them
as explicit coverage strata when planning the intended training distribution.

V9 adds [56 Xavier cells](issue-30-xavier-campaign.md),
[276 Gamma/prototype cells](issue-30-gamma-campaign.md) and
[672 edge-noise cells](issue-30-edge-campaign.md). These have separate bounded
censuses; the combined V9 pilot and hosted setup remain unverified.

The default notebook pilot covers 1,376 declared cells across analytic, causal,
network, structural-function, tree, ensemble and standalone TabForest, fitted Mitra and direct-forest sources.
It uses the explicit 8M-parameter / 1 GiB construction allowance. The V4 local pilot and cost measurements are documented in the
[direct-forest campaign report](issue-30-direct-forest-campaign.md). The older 172-, 140- and 132-cell candidates and four-stratum
demonstration remain selectable. None is a final production
coverage preset: the full #28–#30 portfolio remains in progress. Existing explorer
work remains separate in #126. See the [pilot results](generator-campaign-preset.md)
for measured scope and remaining omissions.

Read the [measured scale limits](generation-scale-measurements.md) before planning
100M: allocation-weighting the small V4 pilot gives about 63 TB for its original
stored archives, or 32.17 TB after lossless compression, and 414 local single-worker
CPU-days. These are sensitivity estimates, not validated production capacity or
forecasts for V5–V9. A several-hours, single-Colab run is not supported by these
measurements.

## First run

1. Open the notebook in Colab and run its pinned setup in a fresh runtime.
2. Mount Drive and choose a named campaign directory under `MyDrive`. Keep that
   exact path after reconnecting. `/content` outside the mounted Drive is temporary.
3. Run the plan cell. It freezes 2,752 requested attempts across 1,376 cells, with
   two attempts per cell and two tasks per shard. Inspect group × shape and
   family × missingness allocations before generation. Use a new directory
   when changing the pilot selector or resource profile.
4. Run the bounded generation cell. Each shard uses its own time/byte guard. The
   default invocation admits at most four shards and uses one worker. Recorded
   terminal rejections do not stop the window; timeouts, pending work and other
   process errors do. A zero process return code is not proof every task succeeded:
   inspect the outcome counts and retained failure records.
   The first window commits only eight tasks; advance the explicit window to
   cover the remaining 1,372 shards. Broad-pilot shard guards are 120 seconds and
   mostly 256 MiB of archives each (2 GiB for source-batch TabForest), not
   campaign-wide limits.
5. Run verification/reload. Check committed, failed and pending counts; verify a
   saved archive and inspect its context/query partition.
6. Rerun generation with the same settings. Completed shards should report zero
   newly generated tasks. Then perform the reset drill below before scaling.

For an existing local environment, use the same notebook data cells with `REPO`
pointing at the pinned checkout, `PYTHON` at its environment's Python executable,
and `OUTPUT` at a durable local path. Skip the Colab-only setup/mount cells. Do not
silently mix a current checkout with an older installed package; the first data
cell prints the imported source location.

## Resume after Colab stops

The persisted plan and archive receipts are the checkpoint. There is no single
volatile in-memory counter that must survive. Each shard has a fixed global ID
interval. Within it, the runner verifies completed archives and skips their IDs,
retains failed attempts and regenerates tasks that never acquired a valid
completion receipt. Small archive groups reduce the amount of work lost between
checkpoints. Runtime interruption can repeat computation; it must not duplicate
committed IDs.

After a runtime reset:

1. Reopen the notebook and rerun pinned setup. The environment may need reinstalling.
2. Mount the same Drive account and select exactly the same `OUTPUT` directory.
3. Rerun the original plan cell. It checks identity instead of overwriting the plan.
4. Rerun the same shard window. Keep seeds, group size, limits, template configs
   and plan unchanged. Completed groups are verified before being skipped.
5. Inspect the aggregate report and saved IDs. Keep failure logs and incomplete
   archives; they explain what happened before the interruption.

For the persistence drill, record a completed archive's receipt SHA256 and IDs,
reset the runtime, remount Drive and verify the same archive again before resuming.
Then confirm unchanged committed counts and zero newly generated tasks for fully
completed shards. This is the hosted durability evidence; a local repeat run is
only local resume evidence. Drive mount operations and local `fsync` do not prove
remote durability on their own.

Use one notebook coordinator per campaign output. Drive is not a distributed
locking service. Do not start a second notebook while the first may still be
running. On local filesystems the writer lock prevents concurrent shard writers;
filesystem-specific locking and persistence require target-runtime verification.

`RETRY_FAILED=False` preserves failed IDs without resampling substitutes.
Set it to `True` only when intentionally retrying the same task IDs, for example
after investigating a transient resource failure. The report retains recovered
failure history. Changing resource caps or recipes changes the frozen request:
create a new plan/output rather than editing `run.json` or deleting receipts.
Repeated deterministic failure is not solved by repeatedly retrying the same draw.

## Reading the artifacts and reports

| Artifact | Meaning |
| --- | --- |
| `requested-plan.json` | Notebook's frozen requested allocation and templates. |
| `coverage-plan.json` | Manifest bound to the generated shard output. |
| `shards/00000000/run.json` | Immutable request for one shard. |
| `groups/.../start-*.json` | IDs admitted for an attempt, not proof they ran. |
| `groups/.../failures-*.jsonl` | Recorded generation/validation failures. |
| `groups/.../data-*.zip` plus matching `.json` | Archive plus completion receipt; both required. |
| Sibling `OUTPUTNAME-100m-demonstration-plan.json` | Planning artifact only; no 100M execution. |
| `coverage-seal.json` | Terminal report/content digest; further writes are refused. |

A campaign report keeps unstarted shards in the requested denominator. Committed,
unresolved failed and pending IDs partition requested IDs. Failed-then-committed
IDs describe historical recovery and are also included in committed. Admission
events include retries; they are not a precise execution count if interruption
occurred between admission and evaluation. An archive without a completion
receipt remains incomplete even if it appears readable.

Inspection verifies archive integrity, membership, task IDs and request binding.
It rejects duplicate committed IDs across archives. It does not replay every
numeric mechanism or measure near-duplicate functions. Reports say
`mechanism_diversity: NOT_MEASURED` for that reason. A complete campaign means
all requested IDs have committed output, not that the dataset is scientifically
sufficient. Stop writers for a final report: campaign inspection takes one shard
lock at a time, not one atomic snapshot of the entire campaign.

`predictor.npz` contains context inputs/labels and query inputs. `truth.npz`
contains privileged information including query labels. Cards and generation
internals support inspection/replay. Do not feed privileged truth or generation
internals into the learner as predictor features. `load_group` is an inspection
API that exposes both sides; loading is not permission to collapse that boundary.

## Designing broad coverage for 100M tasks

Treat 100M as independently sampled source tasks, not rows or repeated episodes
from one frozen function. The planner currently requires per-task recipe sampling
or sampled tree/ensemble construction by default. Other paths need qualification
before contributing to an independent-mechanism count. Setting
`require_fresh=False` explicitly drops this requirement; it does not prove diversity.

Build an explicit allocation across the supported source-backed options and
extensions, using [the delivery scope](generator-delivery-scope.md) and option
progress documents. Preserve source/adaptation/extension labels. Include:

- Families and mechanisms: the supported functional, causal/network, fitted,
  tree/forest/ensemble and other source-derived variants; track unsupported paths.
- Regression, binary and multiclass classification, including class-count regimes.
- Rows, feature counts, context/query sizes, active signal fractions and nuisance
  dimensions, covering small, typical and bounded extreme shapes.
- Root distributions, dependencies, topology/depth/width, nonlinearities,
  coefficient scales and interaction orders where supported.
- Noise scales/laws, missingness regimes, typed encodings and observation effects.
- Selected joint cells such as family × noise, task type × shape and mechanism ×
  missingness. Marginal coverage alone can hide absent combinations.

A `CoverageStratum` contains one explicit request template, integer weight,
minimum allocation and tags. Minimums reserve rare regimes first; remaining mass
uses exact weighted largest-remainder allocation. Tags must match actual template
intent; the planner does not derive them from generated arrays. Use pilot output
measurements to check realized properties, not just tag totals. Do not claim
exhaustive Cartesian coverage. Hierarchical/adaptive mixture policies, expanded
presets and additional diversity diagnostics remain separate unfinished work.

Keep weak but valid draws visible. Investigate numerical invalidity separately
from low signal or difficult class balance. Report failures by stratum before
reallocating: automatically replacing hard draws with easy ones biases the mixture.
The planner counts requested attempts, not a guarantee of 100M accepted outputs.
If a campaign needs a further batch to reach an accepted-output target, preserve
the original history and define a new disjoint global ID range explicitly.

## Scaling and resource measurement

Run representative pilots for each material family/shape/regime, then measure
throughput, serialized bytes, peak process memory, failure rates and output
properties on the intended hardware and storage. The tiny notebook pilot is
insufficient to extrapolate every generator. Include startup and Drive write costs;
large fitted/causal mechanisms may behave very differently from small polynomials.

For a measured stratum, rough serialized storage is allocated tasks × measured
bytes per task. Rough runtime is allocated tasks ÷ measured committed tasks per
second, with explicit allowances for setup, failure/retry work, inspection and
storage overhead. Sum by stratum; do not apply one cheap-family rate to the whole
portfolio. These are estimates, not guarantees. Inspect free disk and runtime
limits before each bounded window. Memory cannot be inferred from archive size.

The plan supports 100M IDs without constructing a 100M-element schedule. Shard
size sets a request slice; group size sets archive checkpoint frequency. Choose
both from pilot measurements. The notebook's 100M demonstration keeps the selected
pilot time/byte caps: large shards may require several resume invocations or may
hit the immutable storage cap. It is not a production-ready resource configuration.
Set adequate limits in a new production plan before launch. Byte/time limits apply
to each shard, not to the entire campaign, and repeated invocations extend total
runtime. There is no automatic campaign-wide spend/storage admission gate here.

Assign explicit disjoint shard windows when scaling. Resume the same window after
interruption; advance only after checking its counts. Archive verification reads
saved bytes, so repeated scans of a 100M campaign are not free. Verify bounded
windows during generation and reserve a full stopped-writer audit for acceptance.
Separate campaigns must coordinate global ID ranges themselves.

## Validation status

See [retained notebook validation history](generation-campaign-validation.md) for
prior local execution and interruption checks. Hosted setup, Drive and actual
Colab reset recovery remain unverified.

## Broader candidate portfolio

The notebook exposes both versions of `generation.generator_campaign()` with
the explicit small-pilot resource profile. Its original default-budget failures remain recorded;
the expanded profile passed all 132 cells after the network-limit consistency fix.
Read the [candidate preset and measured limitations](generator-campaign-preset.md).
Its 100M count still describes proposals rather than guaranteed committed outputs.
The planning-only cell reserves at least 1,000 attempts per cell. Its example
production range starts at 1,000,000,000, separate from pilot/replacement IDs;
coordinate this reservation with other campaigns before execution. Do not replace the pinned checkout with an arbitrary
branch and assume its receipts apply. Hosted setup/reset durability and the complete
production portfolio remain pending qualification.


## Finishing quotas with explicit replacement rounds

The default selector is `broad-with-direct-forests` and the default Drive folder is
`broad-pilot-v5`. Select `broad-with-mitra` for the 172-cell plan,
`broad-with-fitted-trees` for the previous 140-cell plan,
`broad-candidate` for the 132-cell plan or
`four-stratum-demo` for the small demonstration. Existing output directories
must keep their exact original plan; the notebook refuses conflicting changes.
For a persisted replacement plan, use `saved-plan` instead of rebuilding a pilot.

After all original shards have outcomes, inspect the failures. The new sealing
cell verifies the round and prevents further generation/retries in that directory.
Pending, interrupted or unproved outputs block sealing. The following explicit
replacement budget bounds planning: it does not authorize automatic retries or
launch more work. The replacement has fresh IDs beyond the parent's entire
interval and preserves each cell's source controls. It does not transfer failures
to an easier family. The old failures stay in the parent directory.

If replacements are needed, the cell prints a sibling `replacement-<plan-id>`
directory containing `requested-plan.json`. Set `OUTPUT` to that directory and
`PILOT = "saved-plan"`. Run the bounded generation and verification cells as usual.
After reconnecting, rerun setup/mount and use that same path and selector. The
folder, not notebook memory, identifies the round. Repeating the sealing/planning
cell on unchanged output selects the same replacement plan instead of reserving
another interval. Do not generate again in a sealed parent.

Finish the new round before sealing it. Another rejection may need another
separately budgeted round; there is no unlimited loop. Sum committed counts per
cell across all retained rounds against the original targets, and separately
report every proposal and rejection. Successful-generation conditioning can bias
the distribution even when cell quotas are met. Continue the distinct diversity
and quality audits. See [replacement semantics](issue-30-coverage-replacements.md).

The 100M cell must use the original portfolio, not a replacement-only plan with
zero residual weights. It writes its planning artifact outside `OUTPUT`, so it
can be used after sealing without modifying the terminal round. A new production
plan still needs measured resource caps, a coordinated ID interval and a separate
output directory. No 100M generation is launched by the notebook.

The previous notebook's five ordinary data cells passed locally with the 140-cell
profile: the first window saved eight tasks and its repeat generated zero new
tasks (272 original proposals remained outside that window). The replacement
cells were exercised with the real task-221 MLP rejection: the original round
saved one of two tasks, then a saved replacement plan generated task 222. A fresh
notebook namespace reopened that plan, repeated generation produced zero new
tasks, and both rounds retained valid seals. The production planning cell wrote
outside the sealed parent without changing it. The earlier 132-cell and
four-stratum selectors also created and reopened their unchanged plans. Evidence
is ignored under `docs/evidence/issue-30-colab-replacements/`. Setup/download,
Drive mount and a hosted Colab reset were not run by these local checks.

For an existing campaign, preserve its original generating revision as well as
its plan and output directory. The new pin includes a fitted-classifier tie fix
that can correct a previously wrong hard prediction on replay. Do not upgrade
an older run's source in place; use its original notebook/revision to reproduce
that run and a new directory for this version.

Historical validation at `c9bd39d20eb49ce976d5390fac56e936d962497f`:
All six profile selectors passed local plan creation, repeated creation and
saved-plan reload; each identity matched the direct generator API. All code cells
compiled. The four-stratum data-cell pilot also saved eight tasks and resumed
without new generation. Hosted setup, Drive mounts and all 744 proposals were not run.
The 256-task pilot of V6's added cells was executed separately and its scope,
class-balance outcomes and exact-content audit are recorded in the
[frequency report](issue-30-frequency-campaign.md). Evidence is gitignored under
`docs/evidence/issue-30-colab-curriculum-pin/` for the updated pin. Existing V1–V5 plan identities remain
unchanged; use a new directory when selecting a different campaign or source pin.

Newer observation, probability-forest and mixing examples are in the [policy notebook](../notebooks/generation-policies.ipynb); see its [usage guide](generation-policies-guide.md).
