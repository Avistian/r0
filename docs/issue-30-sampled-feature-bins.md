# Sampled-value feature buckets

`SampledBinsObservationStage(SampledBinsPlan(...))` binds the P2 random-cardinality
quantization option (`P2.boundary.02`) to the existing public ordered observation
and saved/online generation interfaces. Each selected continuous column draws a
cardinality from the caller's finite catalog and draws K+1 edges from actual
values of that column. The declared vocabulary retains all K buckets, including
empty buckets when values or sampled edges repeat.

The [TabPFN2 paper, Methods / Post-processing](https://pmc.ncbi.nlm.nih.gov/articles/PMC11711098/)
describes random cardinalities and bin edges sampled from feature values. It does
not specify the cardinality law, replacement, tie handling, fitting population
or behavior beyond sampled endpoints. This implementation labels those choices
as explicit adaptations, not recovered source defaults:

- Uniform selection from a supplied distinct `cardinalities` tuple (1..1024).
- `replacement=True` by default; without replacement, every allowed cardinality
  must fit the declared population before drawing. There is no redraw or collapse.
- `fit_scope="context"` by default: query values cannot change fitted edges.
  Explicit `"population"` uses the full generated feature column. That is a
  generation-time population transform, not a context-fitted learner transform.
  Neither scope reads target labels.
- Sort K+1 sampled edges and use the K−1 interior edges as cutpoints. Ties go
  right; values beyond sampled endpoints stay in the extreme bucket. Duplicate
  edges retain absent buckets. The two outer edges remain in the receipt.
- `kind="categorical"` or `"ordinal"` declares the feature schema. Unselected
  columns, targets and row splits are unchanged. Classification probabilities
  for the original features remain only in private source truth; the lossy
  buckets do not claim to preserve that posterior.

```python
from r0.modules import priors as p

sequence = p.ObservationSequence(
    (
        p.SampledBinsObservationStage(
            p.SampledBinsPlan(
                columns=(0, 2),
                cardinalities=(2, 3, 5),
                fit_scope="context",
            )
        ),
    )
)
observed = p.observe_sequence(source, sequence, seed=7)
p.validate_observation_sequence(observed)
```

Stage receipts contain the fitted row population, sampled original-row indices,
raw sampled values, sorted edges, selected cardinalities, and the enclosing RNG
snapshots. Strict replay rejects changed receipts. Resource admission reserves
the maximum cardinality in the entire supplied catalog before allocation/draws.
A stage after a mask requires complete immediate imputation; already categorical
columns are refused instead of being silently re-binned.

The first public test failed on the absent interface before implementation.
The literal tie fixture has context values all 2 and query values −100,2,100:
three declared buckets produce 0,2,2 and preserve the absent middle bucket.
Other tests check support isolation, actual sampled-row membership, scalar
interval membership, saved/online identity, resume, replay tampering and an
impossible without-replacement catalog.

Run the bounded numeric walkthrough:

```sh
python3 scripts/run_check.py python scripts/sampled_feature_bins_walkthrough.py \
  --out /tmp/r0-sampled-feature-bins-example
```

It checks 24 actual tasks (three target types × two fitting scopes × four IDs),
including scalar bucket assignment, sampled-value provenance, saved/online
identity and zero new resume tasks. The retained report is
[here](examples/sampled-feature-bins/report.json). It does not measure downstream
training benefit or assert source-equivalent unspecified hyperparameters.
