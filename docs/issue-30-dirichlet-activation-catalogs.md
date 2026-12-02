# Per-table activation Dirichlet binding in actual graph/MLP construction

K1.structure.02 already had a standalone activation-prior component. The
[function/converter policy](issue-30-dirichlet-catalogs.md) deliberately left
`JointSamplingContext` activation choices on their original polynomial law.
This follow-up binds the disclosed per-table activation preference to those
actual graph, MLP and standard-activation construction paths.

```python
from r0.modules import priors as p

policy = p.DirichletCatalogPolicy(3.0, 5.0, activation_concentration=7.0).encode()
# dirichlet-catalog-v2/[3.0,5.0,7.0]
```

The optional third value is a total symmetric concentration. Each of `act_type`,
`act_type_plain` and `acts_torch` owns a separate retained Gamma vector; repeated
choices reuse that vector with fresh uniforms. The first two distinguish
standard/plain selector catalogs, and the third chooses a fixed primitive when
that branch is selected. All three policy numbers are included in admission.
Gamma rejection, exact-CDF choice validation and original-stream graph replay
use the existing catalog machinery.

Omitting the third concentration retains the exact v1 encoding, polynomial
activation behavior and prior function/converter law. No global default changes.
The [compatibility receipt](examples/dirichlet-activations/v1-compatibility.json)
compares an actual v1 task's complete recipe and tensors with PR246.

The [public config](../configs/generation/dirichlet-activation-mlp-cpu.json) uses
four fresh MLP-based graph tasks. The [receipt](examples/dirichlet-activations/report.json)
retains activation masses, choice uniforms/indices, function versions and frozen
function fingerprints. Independent Fraction arithmetic reconstructs all choices;
activation vectors and actual functions vary across all four IDs. Saved/online
records and values agree exactly; archive replay passes and resume attempts zero
new tasks. No training was run.

The first authored fixture reused one selector name with different function
catalogs; all four attempts correctly refused the inconsistent contract. Those
[refusals](examples/dirichlet-activations/invalid-catalog-refusals.jsonl) remain
retained. The corrected fixture uses one declared MLP catalog consistently; no
failed task was silently retried or replaced by a different seed.

The [Kumo appendix A.1](https://arxiv.org/html/2611.23001v1#A1.SS1) describes shared
Dirichlet probabilities for activation choices. Concentrations, symmetric law,
separate selector/primitive vectors and the inherited activation catalog are
explicit r0 choices where the exact joint source law is not established. This
binding does not establish a complete source-equivalent Kumo prior or downstream
training benefit.

```sh
python3 scripts/run_check.py python scripts/dirichlet_activation_walkthrough.py \
  --out /tmp/dirichlet-activation-fresh
```
