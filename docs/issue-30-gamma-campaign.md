# Gamma vocabulary and prototype campaign coverage

`generator-campaign-candidate-v8` adds 276 explicitly allocated cells to V7's
428, for **704 cells / 1,408 proposals at a two-proposal floor**. This integrates
Gamma category counts and independent prototype vectors into a resumable campaign.
It does not make the whole #28–#30 portfolio complete.

The added grid crosses:

- Seven existing converter modes, plus all sixteen ordered combinations of
  normal/uniform/Laplace/Student-t center and embedding laws.
- Three count rounding rules: nearest-even, floor and ceil, each followed by +2.
- Regression targets or sampled categorical targets. Classification can be binary
  or multiclass after sampling, so its tag is `sampled-classification`.
- Two explicit regimes: 32 rows/8 context/2 features with Gamma shape 1, rate 2,
  maximum 16, or 128 rows/32 context/4 features with shape 3, rate 0.75, maximum 32.

Half the features are categorical and receive independent Gamma counts; the
others stay continuous. Categorical targets draw another count from the same
regime's law. A maximum is a rejection boundary, not clipping or truncation.
Every task samples fresh counts, graph geometry, mechanisms and converters via
retained per-task construction streams. Counts may coincide between independent
tasks; count uniqueness is not required.

Prototype spans are width 2 in the small regime and 4 in the broad regime,
independent of vocabulary size. Centers and downstream embeddings have independent
raw draws even when their laws agree. The Student-t degrees of freedom are 3.
Existing converter modes keep their distinct numerical-state semantics.
See [Gamma counts](issue-28-gamma-cardinality.md) and
[independent embeddings](issue-28-independent-prototypes.md).

These cells use degree-attachment graphs with two/four nodes, linear Gaussian
matrix mechanisms, Gaussian root functions, 32 calibration rows and independent
frozen calibration. Channel importance and L2 normalization are disabled; node
importance retains the pipeline default. These declared choices isolate the
count/converter combinations. They do not establish every mechanism/converter
cross-product or reconstruct an undisclosed paper prior. Other existing campaign
cells retain their own mechanisms and lifecycles.

```python
from r0.modules import generation as g, priors as p

plan = g.generator_campaign(
    version="generator-campaign-candidate-v8",
    total=1408,
    minimum_per_stratum=2,
    shard_size=2,
    causal_limits=p.CausalLimits(parameters=8_000_000, working_bytes=1024**3),
)
print(g.planned_coverage(plan))
```

Persist the plan before bounded shard execution in a fresh output directory.
The new `gamma` group participates in group → family → shape allocation. Its
floors and residual share are explicit r0 training-distribution choices. Changing
versions changes the overall allocation; existing versions remain reproducible.
Retain all rejected proposals when planning replacements.

## Verification boundary

The Gamma and Xavier campaign suites passed 42 focused tests: the full grid,
prior-request preservation, 100M exact quota/floor arithmetic, JSON reconstruction,
all 23 converter/prototype families with fresh typed graphs and exact replay,
and guarded softmax/prototype archive resume. These are finite checks, not a
statistical or downstream-quality certification.

A separate CPU census generated one task in every added cell: **276 saved,
zero failures**. Every archive was verified, reloaded and replayed exactly for
inputs, targets, scores and context/query indices; typed vocabulary sizes matched
the retained Gamma draws. Observed counts ranged from 2 to 17 in this finite census.
The raw program, per-cell records, archives and focused logs are gitignored under
`docs/evidence/issue-30-gamma-campaign/`. This direct-execution census is not a
guarded throughput measurement or a guarantee about future tail rejections.
All seven earlier campaign factories produced exactly unchanged plan JSON against
the committed V7 factory; their identities are retained in the same packet.

Full-suite acceptance remains pending. The Colab notebook's current `9f7dc93`
pin supports V6; V8 requires a newer checkout and is not silently added to that
pin. Edge innovations and newer observation families still need explicit broad
campaign allocations. Hosted Colab and 100M capacity remain unqualified.
