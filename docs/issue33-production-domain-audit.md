# Production family domain audit

Read-only source audit, 11 December 2026. Bounds below are derived from code, not
measurements of generation success, memory or throughput. No heavy benchmark or
catalog distribution change was performed. Source paths are relative to the repo;
line numbers describe the inspected revision and may move as fixes land.

## Shared blockers, in priority order

1. **Carrier/version propagation.** `generation/lib/dataset_family.py:125–134`
   replaces rows/features on the supplied task without changing its version.
   `priors/lib/linear.py:32–48` caps `linear-v1` at 20,000 rows and explicitly
   allows 60,000 for `linear-production-v1` / `tabicl-large-row-carrier-v1`.
   `linear.py:84–85` forbids using the latter carrier as a standalone generator.
   Author the production version before binding a 60K shape; do not silently
   reinterpret old requests. Root's new `scripts/configure_production_run.py`
   addresses this at configuration creation. Existing manually authored requests
   still need explicit versions. `tabicl_shape_records.py:126` separately chooses
   the carrier from the shape-options version, so both identities must agree.
2. **Causal sampling drops caller budgets.** `generation/lib/requests.py:274–280`
   invokes `sample_recipe` without the request's `causal_limits`.
   `priors/lib/recipe_sampling.py:300–307,350–356` and
   `priors/lib/causal_sampling.py:59–61,116` expose no budget argument in that
   route, even though `sample_causal_recipe` at line 186 already supports it.
   Thus `causal/*` still constructs under default 256 MiB/1M budgets despite a
   production entry declaring 8 GiB/8M. Fix by forwarding optional explicit limits
   without changing RNG keys, draws or default behavior. This is a wiring repair,
   not a reason to weaken admission.
3. **Budget metadata is not the caller's budget.**
   `generation/lib/production_components.py:19–41` places `causal_limits` beside
   the mechanism and updates existing nested `limits` fields. Passing only
   `entry['mechanism']` to `dataset_family_request` does not use this outer metadata;
   callers must also pass `CausalLimits(**entry['causal_limits'])`.
   `network_construction.py:23–25` intentionally rejects differing nested/caller
   limits. Preserve that identity check and bind one consistent budget.
4. **Large-row graph memory guard is binding even at 8 GiB.**
   `priors/lib/joint_graph_admission.py:94–105` includes
   `16 * rows * (48 * total + 4 * fan_in + work_channels + pipeline_work + 8)`.
   Where 256 distinct observed feature channels require `total >= 256`, its
   `16 * 60000 * 48 * 256` term alone is **11,796,480,000 bytes**, exceeding
   8 GiB before targets, functions, raw records or replay. At that total, the
   same isolated term permits fewer than 43,691 rows under 8 GiB; the true
   admitted ceiling is lower. The formula is explicitly conservative, but no
   RSS data in this audit proves it inaccurate for a given recipe. Calibrate
   complete live allocations before revising it; otherwise declare a smaller
   domain or an explicitly funded larger per-producer budget. A sparse topology
   does not remove this total-channel term.
5. **Production carrier exposes a composition compatibility defect.**
   `priors/lib/compositions.py:225–229` treats only `version == 'linear-v1'`
   as a direct linear component; all other versions read `child_config['task']`.
   A `LinearRecipe(version='linear-production-v1')` child has no `task` key.
   `_composition` in `recipe_sampling.py:233–258` can choose linear children
   when inputs are standard Gaussian. This yields a conditional KeyError even
   below 20K when a production carrier is used. Repair type/version dispatch
   without changing sampling and retain old source-record identity. Exercise
   an authored linear child rather than relying on a random draw to hit it.

## Requested shape matrix

`candidate` means no universal shape refusal was identified in this audit, not a
pass. Resource/numerical failures can still occur and all cells remain unmeasured.
Classification outputs up to 100 can increase costs substantially beyond regression.

| Family/path | 1,024 × 64 | 4,096 × 128 | 60,000 × 256 | Safe disposition |
| --- | --- | --- | --- | --- |
| analytic/gp | candidate at hard row boundary | explicit refusal | explicit refusal | Retain ≤1,024 emitted rows; `exact_gp.py:34–35`. Calibration adds up to 512 support rows and dense eigendecomposition remains costly. |
| analytic/periodic | candidate at active-feature boundary | explicit refusal | explicit refusal | Retain ≤64 active features under broad-v1. `recipe_sampling.py:87–88`; family binder currently makes every feature active. Do not silently drop active columns. |
| Other analytic families | candidate | candidate | versioned-carrier candidate | Check composition production-version dispatch; do not infer bounded runtime for up to 64 components / 4,096 basis terms. |
| causal/forward, layered, redirection | default budget despite production metadata | default-budget pressure | carrier and default-budget blockers | Forward explicit limits; admission still depends on drawn graph. No blanket all-draw success claim. |
| network/* including bounded hyperprior | candidate with matching budgets | candidate with matching budgets | carrier plus per-function admission | Keep nested and caller limits identical; measure worst-case widths/outputs. Hyperprior adaptation is already explicitly law-changing, not old P1 parity. |
| graph/* geometry, parents, pipeline | mechanism/ledger dependent | mechanism/ledger dependent | 8 GiB graph bound can deterministically block wide tasks | Retain all families with authored smaller domains or explicitly cost larger host budgets. Do not substitute families or remove replay. |
| graph/source-i2 | proposal/geometry budgets must agree | proposal-dependent | same aggregate bound plus proposal evidence | 2..8 production nodes narrows the old 2..32 law; disclose existing adaptation. Node cap alone does not bound width/ledger costs. |
| fitted-tree/dt, extra_trees, rf, gbdt | candidate under raised nested limits | candidate under raised nested limits | explicit ≤20K prediction-population refusal | Fit population ≤1,024 is distinct from emitted prediction rows ≤20K. Keep both domains. |
| tree/direct-forest | candidate under raised nested limits | candidate under raised nested limits | explicit ≤20K prediction-population refusal | Preserve recipe, population and decoder bounds together. |
| tree hard/soft/pruned/ensemble | candidate | candidate | carrier and evaluated-function limits | No standalone universal 20K recipe cap identified; construction and functional admission still apply. Large multiclass trees need separate limits. |

## Smaller explicit domains versus numeric budget guards

- Exact GP's 1,024-row bound is an algorithm/reference domain, not a stale copy of
  the generic carrier bound. `exact_gp.py:94–110` builds a joint covariance over
  calibration and emitted inputs and uses dense eigendecomposition. Do not replace
  it with approximate GP while retaining the same family identity.
- Periodic broad-v1 draws at most 64 terms and requires one per active input.
  A 256-feature table with only 64 active features would need an explicitly authored
  task/activity policy; the current family binder intentionally activates all
  features. Declaring a ≤64-feature subdomain preserves existing behavior.
- `mitra_recipe.py:48`, `mitra_population.py:29,95,204`,
  `direct_forest_recipe.py:57` and `mixed_feature_population.py:46,145,219`
  bound recipe, population and decoding at 20K. Increasing only the outer task
  carrier is insufficient. Their `.task` properties also reconstruct default
  `linear-v1` tasks, and `dataset_family.py:160–164` compares that task exactly
  with the outer one. A global `linear-production-v1` task can therefore fail
  fitted/direct-forest equality even at small rows. Keep `linear-v1` within those
  domains until a complete versioned source extension is implemented.
- `fitted_population_plan.py:17–22` caps **fit rows** at 1,024, separately from
  emitted task rows. Increasing a prediction-row budget must not increase the
  fit population or alter its law as a side effect.
- `mitra_population.py:33–43` charges `8*(prediction_rows+fit_rows)*(features+1)`
  as extra parameters, plus forest metadata. `mixed_feature_population.py:57–58`
  charges `8*rows*features + 1000*features + 2000`. With an 8M parameter budget,
  the latter alone requires `rows <= floor((8M-1000*f-2000)/(8*f))`, before
  other charged nodes/forest costs: about 7,685 rows at 128 features or 3,780 at
  256. At 4,096×128 this term is 4,324,304; at 60K×256 it is 123,138,000.
  These are retained population/ledger charges, not learned model parameters.
  Merely lifting the 20K literal cannot make 60K×256 pass an 8M budget.
- `tree_extension_sampling.py:126–141` admits worst-case depth/leaves/output width.
  Default max depth 3 gives eight leaves. At 256 features and 100 classes its
  parameter formula alone is 1,562,112, with a working term near 800 MB; default
  1M/256MiB fails before rows matter. Production 8M/8GiB can clear this isolated
  construction term, but runtime admission still needs measurement.

## Optional observation paths retain additional 20K seams

Do not globally replace every `20000`: many control independent calibration or
reference populations, not emitted task rows. Catalog geometry/pipeline paths are
not automatically identical to the separate `actual-batch-graph` routes.

For an explicitly requested >20K observation or batch route, trace the complete
request → execution → retained record → decoder → replay chain. Candidate blockers:

| Path | Exact source seam | Meaning |
| --- | --- | --- |
| Generic signal inspection | `signals.py:26` | `evaluate_signal` rejects >20K inputs; `evaluate_mechanism` is a separate internal path without that check. Generation success does not imply public inspection success. |
| Actual batch graphs | `batch_graph_pass.py:105`; `batch_typed_graph.py:82` | Hard row gate distinct from plain geometry generation. |
| I2 batch variants | `i2_batch_geometry.py:52`; `i2_typed_batch_geometry.py:42` | Per-batch row support remains ≤20K. |
| Batch quantiles/continuations | `batch_quantile_buckets.py:21,46`; `batch_continuation.py:134,313`; `batch_continuation_decoding.py:30` | Both evaluator and retained-state bounds need a versioned extension. |
| Ordered observations | `observation_sequence_evaluation.py:118`; `observation_sequence_output.py:264` | Evaluation and replay/output shape bounds agree at ≤20K. |
| Missingness / query shifts | `missingness.py:158`; `query_shift.py:73` | Full observed table shape bound, distinct from missingness block size at line64. |
| Quantile/target transforms | `quantile_observation.py:67`; `quantile_map.py:20,42`; `target_transform.py:125`; `target_noise.py:119` | Additional task-length gates even with a large carrier. |

## Remaining expected refusals are not all size errors

`MixedFeaturePlan` retains an unbounded geometric cardinality draw with a finite cap
(`mixed_feature_population.py:102–110`). With probability 0.5 and cap 100, a draw
beyond the cap is extremely unlikely but has positive probability; zero expected
refusals over its mathematical support is impossible without a changed bounded law.
The analogous fitted mixed-population contract explicitly documents rejection in
`fitted_population_plan.py:28–33`. Keep those refusals or define a separately reviewed
bounded law; do not silently clip, retry, or claim finite examples prove absence.

The 60K shape options can also refuse an authored 256-feature minimum when
`seq_len_per_gp=True`: `tabicl_shape_sampling.py:45–56,89–101` reduces the
source feature cap to 20 at 60K, then `feature_value:110–112` rejects a conflicting
minimum. For a fixed 60K×256 engineering shape, author `seq_len_per_gp=False` and
record that choice; do not change the pinned source law behind the same options.

## Minimal safe implementation order

1. Add local public-boundary tests for explicit task/shape versions and consistent
   nested/caller budgets; validate fitted/direct-source carrier equality.
2. Forward causal budgets with unchanged defaults and unchanged emitted arrays
   whenever both budgets admit the same draw. Preserve existing record semantics.
3. Fix production-linear component dispatch in composition source-record handling.
4. Encode explicit family domains in the run configuration: GP ≤1,024 rows,
   periodic ≤64 active features, fitted/direct populations ≤20K and their actual
   parameter-derived widths/rows. Do not silently resize an addressed task.
5. For larger graph domains, retain exact failed admission terms and compare with
   measured peak RSS on isolated capped cases before changing guards. Budget each
   concurrent producer separately; an 8 GiB admission allowance is not a measured
   host requirement or a global pool budget.
6. Extend optional large-row observations only as complete versioned paths, with
   original-version replay and boundary/decoder evidence. Keep unimplemented routes
   explicitly unsupported in the production schedule.

All candidate domains still need finite exact-source qualification. None of the
arithmetic above establishes hardware capacity, zero numerical failures, or zero
expected refusals across an unbounded distribution.

## Local repairs after the initial audit

The causal forwarding chain now accepts optional `CausalLimits` all the way from
`RunRequest` to `sample_causal_recipe`, retaining the old default. Public generation
tests first reproduced ignored `nodes=1` limits for all three causal families, then
passed after the repair. They also verify byte-identical default-versus-explicit-default
recipe JSON and identical arrays/splits when the same draw is admitted under larger
limits. This demonstrates propagation, not admission of every production shape.

Composition source-record dispatch now recognizes `linear-production-v1` alongside
`linear-v1`. Public generation/record roundtrip tests first reproduced the KeyError
at 16 and 20,001 rows and now pass with the same retained identity and arrays on
replay. Existing composition and dataset-family suites also passed in the focused
46-test run. Full repository integration checks remain the coordinating agent's
responsibility. No admission constants or distributions were changed by these fixes.
