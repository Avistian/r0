# Shared synthetic fitting populations

T29-05/07 now has a distinct construction primitive for compatible sibling
mechanisms sharing a retained synthetic X/Y table. This is an explicitly named r0
extension, not a claim that a paper prescribes its coupling probabilities.

`SharedFitPopulation` retains inputs, targets, feature cardinalities (zero means
continuous), target/class semantics and the ordered parent-equation identity.
Authored finite tables retain content and declared provenance; they do not prove
historical synthetic generation. `sample_shared_fit_population` reuses the mixed
population laws and retains their raw draws. Replay regenerates and compares
those draws, including class frequencies and mixed feature cardinalities, without
calling a fitting backend. Coherently changing table values and a fit receipt
cannot preserve the original sampled raw custody.

`fit_shared_population_graph` accepts two to 128 sibling node/plan pairs with
identical parent channels, input/output widths and target semantics. A common
table may train DT, ExtraTrees, RF, gradient boosting or CPU XGBoost with different
depths and backend settings. Every mechanism receives its own backend random stream.
Distinct streams do not guarantee different functions: deterministic fitting on
the same data can legitimately return equal functions. XGBoost retains its native
model JSON and exports vector-leaf trees with regression, binary-logistic or
multiclass-probability semantics. Its scalar class-label fit target and vector
probability output are checked separately; sharing labels does not equate those
probabilities with sklearn's hard classifier outputs.

The outer table-resampling policy is explicit:

- `full` uses every population row, in order.
- `shared-bootstrap` uses the same retained row-index sequence at each node.
- `independent-bootstrap` uses a separate retained index sequence per node.

These are **outer fitting-table indices**, not internal RF/ExtraTrees estimator
bootstrap indices. Backend forest bootstrap, feature subsampling and row settings
retain their ordinary separate plan semantics. Sharing support-episode input rows
and sharing one backend forest's fit table already existed; neither is relabeled
as this cross-node X/Y coupling.

`SharedFitResamplingPrior` offers a joint categorical portfolio of mode/count
pairs, permitting dependent choices and rare regimes with explicit weights. The
realized policy and seed are retained and checked against that prior. Fixed
authored policies remain available. Unavailable classes, incompatible geometry
or resource failures are not repaired with hidden retries.

The graph envelope retains the source skeleton, population, sampling policy and
per-node function exports, parameters, seeds and selected X/Y rows. Its `runtime`
is an ordinary frozen functional graph. Aggregate table/export bounds and every
selected row count are admitted before fitting. JSON decoding checks content,
raw draws, parent identity, indices and backend metadata without fitting again.

The targeted tests use explicit authored quadratic/class-label tables, an
independent NumPy index oracle, a separate Gaussian target oracle, backend-disabled
replay, source mismatch, resource rejection and coherent sampled-table mutation.
Transfer benefit, dependence strength and production-scale throughput remain
NOT_MEASURED. Combined-head acceptance is tracked separately.

## Headless generation

The public recipe decoder, `generate_task`, archive loading and original-row
traces preserve this envelope. Construction topology `shared-population-fit`
derives fresh population, resampling and backend seeds from construction seed,
episode seed and global task ID. Resume checks all requested plans and population
laws without fitting again. The example deliberately combines a DT node and an
XGBoost node and offers all three outer row modes:

```sh
r0 generate --config configs/generation/shared-fit-population-cpu.json --out /tmp/shared-fit
```

Repeat the same command to resume. Change `count`, `start` and `group_size` using
the ordinary generation controls. Use a categorical-source or coverage-plan
template to mix these tasks with other generator families; a single shared-fit
configuration does not claim full campaign coverage. A fixed archived envelope
can generate fresh evaluation rows without refitting its shared mechanisms.

Construction `population.kind` is `sampled` (explicit population plan, mixed laws
and provenance) or `authored` (complete content-bound population record).
`resampling.kind` is `fixed` (mode and row count) or `sampled` (joint mode/count
choices and explicit probabilities). Omit a node plan's `rows` when sampling
several row counts; an explicit conflicting count rejects. Every node's realized
plan retains the selected row count. No backend silently receives a substitute
table or target convention.
