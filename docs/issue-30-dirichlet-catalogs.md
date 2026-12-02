# Per-table Dirichlet function and converter preferences

K1.structure.01/.03 require a table-level Dirichlet preference over function and
converter catalogs. The historical `meta` preference uses polynomial weights;
it is not a Dirichlet distribution. `DirichletCatalogPolicy` supplies a separate
opt-in policy, leaving `shared`/`refresh` polynomial behavior and their serialized
records unchanged.

```python
from r0.modules import priors as p

policy = p.DirichletCatalogPolicy(
    function_concentration=3.0,
    converter_concentration=5.0,
).encode()
# Pass categorical_policy=policy to JointSamplingContext or an existing
# GeometryGraphRequest / ConvertedGraphRequest (mode="meta").
```

Each supplied number is the **total concentration**, not each category's alpha.
For a catalog of K choices, the explicit symmetric law draws K independent
Gamma(total/K, 1) masses, then normalizes them. Each named function-family catalog
and `cat_mode` caches its own mass vector for that table; each node/converter
choice uses a fresh uniform and exact-rational inverse CDF over recorded binary64
masses. Conditional function parameters and unrelated categorical choices retain
their existing laws. Root/function/product-child selector names remain separate
catalog scopes; cross-catalog coupling is not invented.

Concentrations must be finite in (0, 1e6]. The paper does not disclose their exact
values or joint hyperprior here; 3 and 5 are explicit caller choices. Symmetry,
independent named scopes and NumPy Gamma addressing are declared r0 choices,
not an assertion of the original source RNG trajectory or complete Kumo prior.
The separately implemented activation prior is not silently selected by this
policy. Global/local default modes refuse this new policy rather than changing
their meaning.

The existing string `categorical_policy` carries a canonical versioned encoding,
so old request dataclasses acquire no empty fields. New retained categorical
records use v2 with versioned Gamma weights and original uniforms; old policies
remain v1. Policy concentrations, Gamma masses and logical draws are included in
admission. Width, positivity and finiteness are checked before decoded vectors
are allocated. Gamma underflow/overflow or insufficient admission fails without
redraw and without publishing the staged RNG state. Continuation retains cached
weights; full graph replay reconstructs Gamma draws from original streams, so
multiplying every mass by two is rejected even though normalized probabilities
would be unchanged.

A fixed construction deliberately keeps one model across tasks. The runnable
[public config](../configs/generation/dirichlet-function-converter-cpu.json)
uses the newly qualified existing `sampled-converted` per-task route to draw fresh
preferences and mechanisms for each addressed table. No other constructor is
added to the per-task whitelist in this change.

```sh
python3 scripts/run_check.py python scripts/dirichlet_catalog_walkthrough.py \
  --out /tmp/dirichlet-catalogs-new
```

The [four-task receipt](examples/dirichlet-catalogs/report.json) retains Gamma
masses, normalized masses, every relevant choice uniform/index and frozen-function
fingerprints. Independent Fraction arithmetic checks each selected index; both
function/converter vectors and realized functions differ across all four IDs.
Saved/online values, targets and recipe records agree exactly; archive replay
validates original streams and resume attempts zero new tasks. No training was run.

The [compatibility receipt](examples/dirichlet-catalogs/legacy.json) records an
identical 98,778-byte snapshot for all six legacy mode/policy combinations and a
complete sampled graph/task. `scripts/dirichlet_legacy_snapshot.py` can emit this
snapshot from both isolated checkouts for direct comparison. The initial four
new tests failed on the absent interface; focused new/legacy checks subsequently
passed. Issue29's separate read-only review found no blocker in inspected
sampling, admission, continuation and replay paths; it did not execute tests.
