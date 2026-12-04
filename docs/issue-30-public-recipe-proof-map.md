# Public recipe verification accounting

The public `priors.Recipe` union contains 73 concrete record types at production
baseline `4a5083c`. These include raw generators, construction wrappers, bound
populations, queries and interventions. They are not 73 interchangeable generator
families. The [machine-readable map](research/recipe-proof-map/records-01.json)
continues in `records-02.json` through `records-08.json`, with exactly one row per
type and separate direct-request, nested realization, conditional numerical,
archive/replay, online identity, source-law and difficulty fields.

This map currently reconciles the observation packet (#170), GP lifecycle packet
(#175) and population lifecycle packet (#179). It is an evidence index for these finite
packets, not a claim that existing tests or other numerical packets are absent.
Historical evidence claims and current replays are recorded separately. Additional packets must be reviewed and added explicitly. No row is a whole-type
or whole-paper certification. The three new packets cover 22 direct types; existing
guarded walkthroughs add two more. Eighteen types have an explicitly scoped
conditional numerical witness in this reconciled set. These are bounded witnesses,
not exhaustive acceptance counts.

## What the dimensions mean

- **Direct request:** that exact class was the top-level recipe sent through the
  public generation runner, decoded replay, saved archive and online stream.
- **Nested realization:** the class occurred within a checked request or was an
  actual construction output. It does not imply a direct public request passed.
- **Conditional numeric:** independent equations checked emitted values given
  retained sampled parameters. This does not reproduce the source sampling law.
- **Nested numeric:** only the explicitly named inner arithmetic was checked.
  Continuous DAG fixtures do not establish categorical converter semantics.
- **Archive/replay and online identity:** exact finite task/provenance comparisons,
  not training optimizer or checkpoint equivalence.
- **Source law and difficulty:** no full-law or useful-difficulty claim follows
  from transport, independent arithmetic or file-path presence.

The observation packet checks observation arithmetic for three authored observation
profiles and related examples, while base-generator numerical correctness remains
unestablished there. A `LinearRecipe` placeholder can construct a `NetworkRecipe`;
counting only the request class hides that distinction. Conversely, seeing a
network record does not verify its full sampling law. The GP and population
packets use continuous native/vector/converted graphs, so categorical pathways
remain separate work.

## Remaining proof and reproduction

Every row retains its remaining work. Types absent from these packets require a
reviewed direct-request delivery witness and independent numerical oracle, or a
precise explanation of why that dimension does not apply. This is a proof backlog,
not an assertion that the production implementation is missing or broken.

Root-level acceptance also needs useful-difficulty and learnability distributions,
source-paper configuration coverage, and training readiness. Other tree, network,
activation and learning-curve packets must be considered separately; they are not
automatically promoted into this map by matching names or paths. No scaling
qualification is inferred.

```sh
python scripts/run_check.py python scripts/check_recipe_proof_map.py
```

This checks unique complete public-type accounting and required fields. It does
not evaluate the scientific truth of claims. A new union member deliberately
requires a new row instead of silently appearing as verified.

## Existing proof reused, not replaced

The map retains inspected historical documentation claims with exact documentation
hashes, declared execution identities where available, and NOT_RUN current-replay
states. These are author claims, not new independent acceptance; ignored raw
artifacts were not reopened. For example, the P1 network audit already reports
SciPy noise-scale quantiles and generated-value traces at source `211a4df`.
Their absence from the three new packets does not mean that proof is absent.

Four existing verification programs were rerun unchanged. The retained
[replay summary](examples/existing-recipe-replay/summary.json) and per-case outputs
record linear scalar/noise coupling, seven grouped-linear and six quadratic
scalar/guarded-save/resume cases at main `4a5083c`, and 32 functional graph cases
at integrated runtime `a1c9d89`. The latter independently checks eight functions
under four root bases and nonlinear descendants. Scalar checks cover one selected
row per workload; broad shapes do not make those exhaustive numerical proofs.
These programs do not establish online identity or a complete source prior.

The map is deliberately frozen at this inspected scope. NOT_YET_RECONCILED means
older evidence still needs review, not that implementation or correctness is
missing. No additional family verification was launched solely to fill a row.
