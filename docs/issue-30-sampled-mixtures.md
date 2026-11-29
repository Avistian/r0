# Sampled outer mixture weights

`CoverageMixturePrior` samples one shared weight vector for a finite generation
campaign. It is distinct from independently sampling each dataset's mechanism
parameters and from categorical family selection on each task. Concentrations
replace the template's fixed stratum weights; the original template and
concentrations remain in the sampling receipt.

Each positive concentration produces an independent unit-scale Gamma draw in
canonical stratum-key order. Normalized masses give Dirichlet residual weights.
Zero concentration explicitly excludes a stratum from the residual allocation;
its declared minimum quota is still reserved. This zero-component convention
and exact quota construction are named r0 extensions, not an assertion about
any paper's production mixture. Homogeneous concentrations, asymmetric task
preferences and sparse active-component sets are configurable.

Minimums are allocated first. Remaining integer proposals use largest remainders
with key-order tie breaking. Apportionment uses exact fractions of the sampled
binary64 Gamma masses, avoiding arbitrary integer quantization of weights.
Reported probabilities are floating-point residual shares; finite-sample task
shares can differ because of minimums and integer quotas. They are not per-task
categorical selection probabilities. Task execution remains canonical stratum
blocks through the existing coverage runner.

The receipt retains the complete prior, Gamma masses, normalized probabilities,
exact counts, initial/final NumPy snapshots, raw draw and concrete `CoveragePlan`.
Its identity includes all sampling custody: two draws that happen to produce the
same integer plan still have distinct receipt identities. Decoding replays the
sampler and compares the entire receipt. All five supported random engines work;
replay requires the recorded NumPy environment. Undefined/zero Gamma draws and
normalization underflow fail without clipping, resampling or advancing the caller
stream. Generation failures do not redraw the mixture or transfer quota.

## Public API

```python
import numpy as np
from r0.modules import generation as g

# template is a CoveragePlan with named strata and explicit minimum quotas.
prior = g.CoverageMixturePrior(
    template,
    (("linear", 0.5), ("polynomial", 4.0), ("rff", 0.0)),
)
sampled = g.sample_coverage_mixture(prior, rng=np.random.default_rng(2026))
# Save sampled.to_json() before scheduling work; replay that same receipt on resume.
```

The prior requires every template stratum exactly once and at least one positive
concentration. Fixed hierarchical branch weighting already exists in
`CoveragePlan`; this flat prior rejects hierarchy rather than silently overwriting
its conditional semantics. Sampled hierarchical branches and automatic custody
composition into curricula remain separate work. Direct access to `sampled.plan`
is useful for allocation inspection, but use the mixture runner below to persist
sampling custody alongside generated archives.

## Generate, inspect and resume

The example contains one retained mixture draw for eight fresh source tasks:

```sh
r0 generate-mixture --config configs/generation/sampled-mixture-cpu.json --out mixture-data --shard 0
r0 generate-mixture --config configs/generation/sampled-mixture-cpu.json --out mixture-data --shard 1
r0 generate-mixture --config configs/generation/sampled-mixture-cpu.json --out mixture-data --shard 2
r0 inspect-mixture --config configs/generation/sampled-mixture-cpu.json --out mixture-data
```

Each command handles one bounded shard. Repeating it verifies and skips saved
outputs. The root `mixture-sampling.json` binds the full receipt, while the existing
coverage manifest and run headers bind realized quotas and task IDs. Outputs from
another draw are rejected even if its integer quotas match. Missing sampling
custody is not silently adopted from existing coverage output. The API exposes
`run_mixture_shard`, `inspect_mixture` and `load_sampled_mixture`; failed retries
remain an explicit runner choice and preserve failure history.

Existing 4096-stratum and 100M-proposal planning caps apply. One bounded raw draw
retains at most 4096 masses; the receipt is limited to 32 MiB. This is not a claim
of 100M throughput or storage qualification. No automatic campaign launch, paid
execution, training feedback or protected milestone signal is used. Adaptive
policy updates, downstream benefit and training consumption remain unmeasured.

## Validation scope

Tests compare all five engines against independent Gamma draws and exact rational
allocation, including rare floors, zero residual components, 100M exact totals,
canonical key order, full replay, tampered receipts, post-draw failure rollback,
saved generation and resume. CLI and existing coverage/curriculum regressions
are checked separately. Evidence is gitignored under
`docs/evidence/issue-30-sampled-mixtures/`; focused checks do not establish the
remaining policy portfolio or full generator acceptance.

The checked CLI example committed all eight requested tasks with counts 1 linear,
6 polynomial and 1 reserved RFF task, zero failed or pending IDs, and 38,882 archive
bytes. These are local pilot measurements, not a production-throughput forecast.

The separate [correlated logistic-normal option](issue-30-correlated-mixtures.md)
uses shared Gaussian factors for outer preferences and the same saved mixture
runner. Its law is explicit in the receipt; the Gamma prior keeps its existing
version and identities. Neither option is an IID per-table categorical selector.
