# Subgroup-bound TabICL tree generation

The tree path retains the sampled group and subgroup, actual normalized root
population, per-table architecture, sampled tree parameters, fitted tree records,
and finite-table feature/target conversion. Regression, binary classification and
multiclass classification use the same scalar source with explicit conversion
options. Requested class count remains distinct from occupied labels.

`sample_tabicl_subgroup_tree` accepts an explicit subgroup, task, conversion
options and eight independent random generators. `recipe_from_dict`,
`generate_task` and `explain_generation` share its retained recipe. ZIP archives
use the ordinary generation save/load functions. Loading or inspecting an archive
validates retained fitted records without importing XGBoost or refitting trees.
Fresh construction requires the existing CPU XGBoost backend.

Following the pinned TabICL source, each tree table overrides subgroup MLP depth,
width and causal geometry: one or two hidden stages, widths from three through
nine, and a scalar output. Group root and noise-presampling controls and subgroup
noise remain bound to the table. Each fit consumes the actual normalized parent
rows, including outputs from preceding fitted trees. Replacing these with newly
drawn independent roots would change the source distribution.

This implements the source geometry and sampling laws using NumPy streams and
r0's existing CPU fitting settings; it does not claim upstream bitwise identity.
The standalone wrapper does not yet supply campaign addressing, source shape
sampling, split repair, retries, or a fresh 70/30 mixed runner. Those remain
integration work. Tiny saved-table checks establish replay correctness, not
production throughput or 100M-dataset readiness. Full-check acceptance remains
pending until the complete integrated commit passes the repository gate.
