# Candidate generator campaign

The optional [V7 extension](issue-30-xavier-campaign.md) adds 56 explicit Xavier
architecture/law/shape cells to V6, for 428 cells. The default API version below
remains V1 for compatibility; select newer versions explicitly.
[V8](issue-30-gamma-campaign.md) additionally allocates 276 Gamma-count and
prototype cells, for 704 total cells. [V9](issue-30-edge-campaign.md) adds 672
fresh edge-noise cells, for 1,376 total cells.
[V10](issue-30-observation-campaign.md) adds 56 joint observation/population-fit
cells, for 1,432 total cells; the campaign notebook now pins this checkpoint and defaults to V10.

`generation.generator_campaign()` creates a reproducible **plan**, with a default
100M proposed source-task IDs, 128-task shards and a minimum of 1,000 proposals
per coverage cell. It does not execute generation. Its version is
`generator-campaign-candidate-v1`; the candidate label is intentional. It is not
yet a production-ready 100M preset or evidence that all #28–#30 options are covered.

The plan contains 132 cells: 33 source choices crossed with four task regimes.
Quotas allocate residual counts equally through group → family → regime after
reserving all cell minimums. Groups therefore do not get more residual budget
merely because they contain more named families. Floors can affect group totals.
These are explicit r0 allocation choices, not weights claimed from a paper.

| Group | Included source choices |
| --- | --- |
| Analytic | Linear, grouped linear, polynomial, quadratic, random Fourier, periodic, radial, sinusoidal, exact GP and composition; existing `broad-v1` sampling ranges. |
| Causal | Forward, layered and redirection graphs using `causal-activated-v1`. |
| Network | Dense, individual-sparse, block-sparse, skip, residual, irregular and gated; Gaussian/uniform/Student weights, tanh/ReLU/sine activations, homogeneous and heterogeneous activation selection. |
| Structural | Each of the eight joint-function families (`mlp`, `tree`, `disc`, `lin`, `quad`, `gp`, `em`, `prod`) on an explicit three-node DAG; Gaussian/uniform/ball/covariance root choices. |
| Tree | Hard, soft, hard-pruned and soft-pruned model-leaf trees. |
| Ensemble | Random one-to-four member hard/soft/pruned trees with Dirichlet weights. |

The four regimes are 32 rows / 4 context / 4 features regression; 128 / 64 / 8
binary with separation 0.5; 128 / 16 / 8 five-class tasks with declared offsets
`(0,-1,-2,-3,-4)` and separation 2; and 64 / 8 / 32 noisy regression. Class offsets
encourage imbalance but do not guarantee realized frequencies or class coverage.
The model's structural active channels and analytic active-feature semantics
remain distinct; the template field does not establish realized sparsity for all
families.

Missingness rotates deterministically across source/regime cells: none, MCAR,
MAR, self-MNAR, row, block, monotone and column dropout. MCAR in the wide-noisy
regime uses 0.98 missing probability; other constant-probability modes use 0.15.
Monotone uses that value as a per-column dropout hazard. MAR retains the last
column as its observed conditioning variable. This rotation provides selected
joint combinations, not a full factorial or pairwise-coverage guarantee.

All included source paths resample per task ID. Frozen-recipe replay and resume
still use the retained mechanism. Unique IDs or seeds do not prove unique tasks,
so inspect observed-content duplicate reports as well as allocation counts.

## Pilot and current limits

The first two-proposal-per-cell pilot found 11 failing cells. Six were caused by
a model-leaf routing helper retaining classification separation after converting
its internal task to regression. The helper now resets its internal separation,
while preserving the original outer classification task, offsets and separation.
The added binary/five-class check compares raw scores with independent matrix
arithmetic. All six affected pilot cells then passed with the same IDs and seeds.

Five failures remained under the unchanged declared limits:

- `structural.em.wide-noisy`, `structural.prod.small-context` and
  `structural.tree.wide-noisy`: aggregate parameter/workspace admission.
- `structural.mlp.binary`: retained raw-draw record limit.
- `structural.mlp.rare-multiclass`: uncertified finite second moments for
  functional normalization.

These are retained failures, not hidden retries or removed strata. Two proposals
per cell are a diagnostic sample, not a reliable failure-rate estimate. Until
these failures and rejection/replacement policy are resolved, do not treat the
100M proposal quota as a promise of 100M successfully committed datasets. The
candidate should be used for bounded pilots and further development.

A same-ID budget probe subsequently isolated the rejection controls without
changing the candidate plan or removing any family:

| Failing task ID | Budget counterfactual and result |
| --- | --- |
| 182 (`em`) | Increasing only workspace from 256 MiB to 1 GiB passes; increasing only parameter allowance does not. Admission estimates 314,654,936 working bytes. |
| 200 (`mlp`, binary) | Increasing only parameter allowance from 1M to 4M passes; increasing only workspace does not. Parameter allowance also bounds retained raw-record space. |
| 212 (`prod`) | Both increases are needed: admission estimates 1,620,352 parameters and 329,447,184 working bytes. With both increases the task passes. |
| 231 (`tree`) | Admission estimates 3,577,368 parameters and 749,906,496 working bytes. Both increases clear this initial gate, but the remaining raw-record allowance is still insufficient. |
| 203 (`mlp`, multiclass) | Neither increase, separately or together, resolves uncertified output moments. This is a separate mathematical certification limitation. |

Each probe also replayed the companion task in its cell successfully. These are
conservative admission estimates, not measured peak RSS. The results do not
justify globally raising limits or establish coverage over other seeds. They
identify the budget axes needed for an explicit future resource profile; the
candidate defaults and existing output identities remain unchanged. Ignored
`docs/evidence/issue-30-campaign-admission/` retains the joint-budget probe and
independent one-control-at-a-time probes, including all failures.

The task-203 moment failure was subsequently resolved by retaining a stronger
[exponential-moment certificate](issue-28-exponential-moments.md) through its
Gaussian affine/ELU path. Its original two-task shard now saves, reloads and
resumes successfully with unchanged controls and IDs. The four resource-failing
IDs remain unresolved under the candidate defaults. The historical pilot counts
below have not been replaced by a new whole-portfolio run.

The subsequent archive pilot retained 254 tasks in 127 passing cells, totaling
22,400 rows and 75,919,605 archive bytes. Five cells still failed. No exact
observed-content repeats occurred within the two-task passing cells; cross-cell
duplicates were not measured. Summed per-cell generation/validation/archive time
was 54.18 seconds on this aarch64 CPU environment with numerical thread counts
set to one. This small, two-draw sample is not a throughput forecast for 100M,
Drive storage or wider configurations.

Ignored evidence is in `docs/evidence/issue-30-campaign-candidate/`: original
plan/report, failed traces, classification regression RED/GREEN, unchanged-ID
rechecks and the subsequent archive pilot. The direct portfolio pilot and guarded
shard/resume tests are separate evidence. Hosted Colab and full-scale generation
remain NOT_RUN.

## Use and remaining portfolio work

```python
from r0.modules import generation as g

# Inspect the pilot plan before selecting any work.
pilot = g.generator_campaign(total=264, minimum_per_stratum=2, shard_size=2)
report = g.planned_coverage(pilot)
# Explicitly select a shard. Repeat the same call and directory to resume it.
result = g.run_coverage_shard(pilot, 0, output_directory)
```

Persist `plan.to_json()` and its identity with each campaign; never change a plan
inside its existing output directory. The large default plan remains planning
only. Use outcome and content audits, and retain failed task identities and causes.

An explicit resource profile can be supplied for a separate campaign:

```python
from r0.modules import priors as p

expanded = g.generator_campaign(
    total=264,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

These limits are retained in every stratum request and participate in the plan
identity. Source choices, allocation counts, task IDs and sampling seeds stay the
same. The default remains unchanged when `causal_limits` is omitted. Use a new
output directory for a changed plan. The bounds are conservative construction
admission estimates, not an operating-system memory cap or a measured RSS promise;
the runtime/interpreter and archives have separate costs. A larger allowance is
not a retry policy and does not guarantee admission of every sampled mechanism.

The expanded-profile pilot at source `d5c5e0a` passed all 132 cells, generating,
saving and reloading 264 tasks (23,232 rows). It retained 151,147,310 archive bytes,
with 264 distinct exact observed-content signatures across all cells and zero
duplicate occurrences. Summed per-cell generation, validation and archive time
was 104.64 seconds; Linux process peak RSS was 626,200 KiB, including the Python
and numerical-library baseline. Numerical thread counts were one on this aarch64
CPU environment. This is a small diagnostic pilot, not a failure-rate guarantee
or a throughput/storage forecast for 100M or Colab Drive.

The first expanded-profile archive run passed 104 cells and rejected all 28 network
cells because their embedded sampling requests retained default limits. The fix
passes the explicit profile into both outer requests and network templates; it
does not relax the consistency check. Both runs and their plans are retained in
ignored `docs/evidence/issue-30-campaign-admission/expanded-archive/` and
`expanded-archive-v2/`. The original default-budget failures remain historical
evidence. Guarded tree and network shard checks separately verify persistence and
zero-generation resume. Full generator acceptance and broader-seed qualification
remain pending.

This candidate still omits standalone fitted/oblivious/correlated tree portfolios,
category/mixed-root tree cells, native typed structural populations, other topology
families, convolution, intervention portfolios and full source-specific hyperprior
coverage. More task shapes, roots, observation transforms and target/difficulty
regimes are required. It also does not implement random/adaptive/cost-aware outer
policies. These omissions stay in #28–#30; they are not moved to #126. The Colab
notebook still uses its earlier bounded demonstration until this candidate is
qualified and the remaining generator coverage is integrated.

## V2: standalone fitted trees in the same campaign

Select `version="generator-campaign-candidate-v2"` to include eight additional
TabForest cells. V1 remains the default; its serialized plan and identity are
unchanged. V2 has 140 cells, preserves every existing family, and adds a seventh
quota group, `fitted-tree`. As with V1, the hierarchy balances group → family →
shape after reserving floors. Adding a group changes allocations and source-ID
ranges: use a new output directory, never resume a V1 directory with a V2 plan.

The two added families are `tabforest-numeric` and `tabforest-mixed`. Each has:

| Shape | Rows / context | Features | Classes | Independent fitting base / depth |
| --- | --- | --- | --- | --- |
| `small-context` | 32 / 4 | sampled 3–7 | sampled 2–9 | 64 / sampled 1–7 |
| `binary` | 128 / 64 | sampled 3–15 | 2 | 1000 / sampled 1–24 |
| `source-batch` | 10000 / 5000 | sampled 3–99 | sampled 2–9 | 1000 / sampled 1–24 |
| `paper-depth` | 256 / 32 | fixed 32 | sampled 2–9 | 1024 / fixed 25 |

Mixed inputs use the source-shaped categorical-fraction and shifted-geometric
cardinality laws; a draw can select no categorical columns. Numeric inputs disable
that conversion. Both paths fit a new independent tree per source ID. A frozen
realized task is rejected by the independent-source campaign gate. The quantile
maps fit the whole emitted batch, including query rows; this is explicitly the
historical source lifecycle, not context-only preprocessing. The source-shaped
RNG policy remains the documented r0 adaptation. Other than the binary cell,
task tags say `sampled-classification` because a draw may have two or more classes.

No extra missingness is attached to these variable-width cells. Their missingness
tag is `none`; this does not imply full interactions between native categories
and observation mechanisms. The source-batch cells permit up to 2 GiB of saved
output per shard; other added cells retain 256 MiB. These are storage ceilings,
not reservations or size estimates. All cells retain a 120-second shard deadline.
Tune shard sizes from measured pilots; a large shard can still exceed either
limit and does not silently bypass it.

```python
plan = g.generator_campaign(
    version="generator-campaign-candidate-v2",
    total=280,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

The same profile can plan 100M proposed task IDs with minimum 1,000 per cell.
That is a quota calculation, not evidence of 100M completed tasks, manageable
storage, downstream quality, or an hours-long runtime. Source-batch cells emit
10,000 rows per task and need particular attention in storage/cost planning.
The previously qualified V1 pilot does not establish V2 acceptance at its changed
IDs; V2 has its own saved pilot evidence under ignored
`docs/evidence/issue-30-tabforest-campaign/`.

The V2 two-proposal-per-cell archive pilot passed **139 of 140 cells**. Its
successful whole-cell archives contain 278 tasks, 64,832 rows and 122,076,410
bytes, with 278 distinct exact observed-content signatures and no exact duplicate
occurrences. Summed cell time was 63.65 seconds; process peak RSS was 537,724 KiB
on the local ARM environment with one numerical thread, including interpreter
memory. This is a small-pilot measurement, not a 100M runtime/storage forecast.

The failing cell is `structural.mlp.small-context` at its new V2 source-ID range.
A separate guarded run persisted one successful companion task and one
`source-generation:uncertified-moments` rejection. No family, allocation or
normalization check was removed to make the pilot green. All eight added
TabForest cells passed separately through the guarded shard path, and selected
binary shards resumed without additional generation. Further moment analysis
and the successful-task/rejection policy remain necessary before treating V2
as a production preset. The final complete repository checks also remain pending.

## V3 adds standalone Mitra coverage

`generator-campaign-candidate-v3` keeps the V2 cells and adds **32 Mitra cells**,
for **172 cells** total. V1 and V2 retain their identities and definitions. The
new `mitra` group crosses four fitted backends (`dt`, `extra_trees`, `rf`, `gbdt`)
with numeric/mixed feature populations and these four explicit regimes:

| Shape | Task | Rows / context | Features | Fit rows / depth / estimators |
| --- | --- | --- | --- | --- |
| `small-regression` | regression | 32 / 4 | 4 | 32 / 3 / 2 |
| `binary` | binary | 128 / 64 | 8 | 128 / 6 / 4 |
| `multiclass` | 5 classes | 256 / 32 | 16 | 256 / 12 / 8 |
| `wide-regression` | regression | 256 / 128 | 64 | 1024 / 25 / 8 |

DT uses its single tree; the common plan's estimator count does not make DT an
ensemble. Numeric cells have no categorical columns. Mixed cells draw the
categorical fraction uniformly from `[0.2,0.8)` and positive-geometric cardinalities;
wide mixed regression uses the explicit Dirichlet probability extension, while
other mixed cells use uniform category masses. Fresh rows share the fit's feature
laws and receive hard backend predictions. Every source task fits a new mechanism.
These are declared r0 coverage settings, not recovered Mitra mixture weights or
undisclosed hyperparameter distributions. See [the Mitra task contract](issue-28-mitra-populations.md).

```python
plan = g.generator_campaign(
    version="generator-campaign-candidate-v3",
    total=344,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
```

Added cells have a 120-second shard deadline and 256 MiB archive ceiling. The
preflight includes the fitted forest and retained population tables together.
No missingness is attached to these new cells; their tags explicitly say `none`.
The 100M allocation preserves per-cell floors but now divides the remainder among
an additional top-level group. Do not reuse a V2 output directory for V3. Each
version is a different immutable proposal plan with different source-ID ranges.

V3 does not cover the entire paper inventory, every native-category/observation
interaction, all fresh-feature lifecycle alternatives, or downstream quality.
Its availability is not full-generator or 100M-scale acceptance.

The local V3 pilot met all **172 two-task quotas** across two sealed rounds:
**345 proposals, 344 committed tasks, one retained rejection**. It reopened all
344 saved tasks (75,648 rows), found 344 distinct exact observed-content signatures,
and no exact duplicates. The first round's rejected cell was
`structural.mlp.wide-noisy`; its replacement used a fresh source ID in the same
cell. All 64 proposals in the 32 added Mitra cells succeeded.

The in-process pilot took 199.30 seconds on the local ARM CPU with one numerical
thread, including generation, sealing, reopening and auditing. It used the campaign
writer lease; guarded subprocess execution and resume were checked separately.
It is not a forecast for 100M tasks. Evidence and the independent per-cell count
sum are ignored under `docs/evidence/issue-30-mitra-campaign/`. Full repository
verification and broader scientific/diversity qualification remain pending.

## V4 direct-forest expansion

The opt-in [V4 campaign](issue-30-direct-forest-campaign.md) adds 24 standalone
direct-forest cells, for 196 total, retaining every V3 cell. Its source rules,
row-owned versus frozen lifecycles, shapes and limits are documented separately.

## V11 fresh source expansion

The opt-in [V11 campaign](generation-campaign-v11.md) retains V10 and adds
180 explicit I1 retry/I2 graph-proposal strata, for 1,612 total. It supports
the same offline writer and online coverage stream. See its guide for class-count
semantics, quotas, resource limits and remaining coverage qualifications.

The opt-in [V12 campaign](generation-campaign-v12.md) retains all 1,612 V11
source requests and adds 24 fresh-network k-means/farthest-point observation
strata. Its 1,636-cell allocation remains an authored r0 portfolio, not an
exhaustive paper-composition claim; use its separate plan identity and output.

The opt-in [V13 campaign](generation-campaign-v13.md) retains V12 and adds 48
shared-fit/ordered-observation cells, spanning backend pairs, regression/binary
contracts, three outer row policies and two explicit severity pipelines. Its
1,684-cell portfolio remains selected coverage, with unqualified combinations
listed explicitly in the V13 guide.
