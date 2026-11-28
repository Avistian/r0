# Candidate generator campaign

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
