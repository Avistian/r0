# Read-only integration audit

Exact source head: 623e0b3fb16c1d39cfbe5e8214776fe8a7e0e5b6
Checkout: /tmp/r0-combined-review, clean at start and end.
Reviewer scope: targeted integration/source inspection and stdlib-only manifest checks; no test execution or benchmark. Root's independent timed check is separate.

No new source integration blocker found in the inspected paths.

- PFN GP implementation/strict inspection files match reviewed c77b101 exactly; BaseRecipe dispatch, version decoder with caller limits, public GP facade and inspection entry remain reachable. Fixed/Gamma prior discriminator preserved.
- P1/M2 implementation/strict inspection files match reviewed7e8b4f52 exactly. PopulationRecipe union/runtime tuple/decoder/dispatch retain PaperClassBoundaryRecipe. Ordered feature stage retains decoder/evaluator/public export and clears posterior on applied categorization.
- Full-hyperprior TA public recipe union/decoder/generate/inspection remain present; construction task extraction, split-independent keyed constructor and full_hyperprior_matches remain joined. Final strict population-task validator replaces the dtype-alias-vulnerable ad hoc comparison.
- Quality versions1/2/3 are admitted at the public request seam; generation and request matching dispatch the wrapper before ordinary source handling. Frozen native/converted emission and request+initial-stream checks remain joined. v3 accepted observed outputs run terminal projection and clear posterior; earlier version refusal semantics remain explicit.
- All19 registered ordered-observation stages have decoder construction, evaluator reference and public facade export. Rotation, projection, P1/M2 categorization, Kumo coarsening/high-cardinality/relabel, sampled bins, subgroup/shortcut, support target transformation and target-noise unions survive integration.
- Kumo argmax uses_uniforms corrections survive in both typed_batch_materialization and converted_causal_records; stochastic moment qualification remains separate. Cluster slot binding/product child-profile propagation, Dirichlet catalog policy and positive-domain literal log implementation remain present.
- Eleven fast manifests contain304 entries: no missing paths, blank entries, duplicate entries, directory/file overlap or whole-file/node-selector overlap. All three GP/P1/M2 focused files are present in their fragments. Makefile consumes base+wildcard fragments with thread bounds; test-all/check-all and12-shard CI retain exhaustive collection, not the fast manifest.
- No production numerical run was repeated for this audit. This does not certify every generator's paper equivalence, all Cartesian combinations, hosted readiness or downstream training benefit.

Separately, root's initial final check caught Markdown embedded-Python formatting in the guide. PR214 head9d2e23c fixes only that Markdown file and passed its normal commit hook. Source audit remains against623e0b3; root should verify the final merge differs only by that documentation change.

Final documentation merge verified: dffdeba4736dae6c726df916072349031287f77a is clean and differs from623e0b3 only in docs/diverse-datasets-training.md (15insertions/11deletions), exactly matching reviewed formatter commit9d2e23c. Production source and fast manifests are unchanged; source audit carries forward.
