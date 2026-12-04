# Explicit high-row TabICL carriers and actual tree fits

The existing source shape sampler could declare rows above20000, but its shared
`linear-v1` task carrier rejected those draws before graph construction. Actual
TabICL XGBoost fitting separately rejected populations above1024rows. These are r0
operational limits, not [TabICL Appendix D.1](https://arxiv.org/html/2502.05564v1#A4.SS1)'s
three-phase row curriculum.

The opt-in shape-options version `tabicl-9530bd6-shape-large-rows-v1` now selects a
`tabicl-large-row-carrier-v1` task envelope with a60000-row ceiling. Both versions
retain the same fields and exact shape RNG draws. Old shape options still select
`linear-v1`, whose20000-row ceiling and serialized records remain unchanged. The
large carrier cannot emit a standalone linear task; an enclosing generator
must supply its mechanism. Source/graph working-memory and parameter admission
remain in force, as do the other families' existing independent bounds.

Source tree construction forwards this opt-in to
`population-xgboost-hist-large-rows-v1`, and its independent budget-plan companion
`independent-xgboost-hist-large-rows-v1`. Both keep existing estimator/depth/width
bounds, whole-population fitting, raw-draw ownership, prospective fit/model/array
workspace estimates, and frozen backend-free decoding. They do not subsample fit
rows. Their existing retained primitive-array ceiling is enforced before work;
a60000-row scalar or narrow-vector fit is admissible, arbitrarily wide fits are not.
Default independent/population fit versions retain their1024-row bounds.

Decoding accepts these versions only at explicitly named shape and XGBoost plan
seams. Default strict record decoders retain their existing exact version check.
Caller-owned limits must admit the declared source budgets: the default256MiB
caller must refuse an archive declaring3GiB, even when the observed run used less.

## Limits and evidence

The focused cases cover20001/40000/60000-row carrier boundaries, unchanged old
shape RNG records, standalone refusal, full1100-row backend target draws, frozen
reopening with backend training disabled, and pre-RNG working-budget rejection.
No protected evaluation or training code changes.

A selected noncausal MLP source at60000×4 completed construction in61.42s and
actual generation in98.58s cumulative, with peak RSS602656KiB. Its bounded3GiB
admission estimate includes conservative repeated replay/serialization buffers;
this is not a measured3GiB allocation. Prior1/2GiB admission refusals remain
recorded. The default caller's later decode refusal is separate from successful
generation and is expected.

The public saved/online delivery examples are in
`configs/generation/tabicl-large-mlp-cpu.json` and
`configs/generation/tabicl-large-tree-cpu.json`. Both60000×2 cases completed1/1,
matched saved/online inputs, targets and recipe bytes, reopened with explicit
caller limits, and resumed with0attempts and0training acknowledgements. The
[receipt](research/tabicl-large-rows/receipt.json) retains config/archive hashes,
raw-array dimensions/class counts, and the historical tree3GiB refusal beside
the same fixed treeID's4GiB success. Its prospective aggregate estimate was
3908068243bytes, so the smaller-cap refusal was correct. No fit rows or sampled
architecture were changed.

| Selected case | Declared cap | Packet seconds | Peak process RSS KiB |
| --- | ---: | ---: | ---: |
| MLP ID2 |3GiB|203.97|668488|
| Tree ID0 |4GiB|211.11|1337360|

These include saved generation, loading, explicit-cap decoding, online delivery
and resume. Process RSS is not aggregate simultaneous worker RSS. MLP ID2 was
selected after inspecting eight architectures for a bounded fixture; treeID0 was
fixed before fitting. These selected cases are not a distribution-wide success
rate or a complete70/30-mixture campaign. Limited independent source review found
no concrete blocker in the inspected version/cap/decoder seams; it was not an
independent execution or all-version review.

Generic observation sequences, signal inspection on arbitrary new input arrays,
and other fitting families retain their existing20000/1024-row limits. They are
not silently enabled by this source route. Source-scale training, full70/30-mixture
coverage, throughput and scientific usefulness remain separate qualifications.

The optional full schedule manifest
`configs/generation/tabicl-paper-row-curriculum-large.json` applies the explicit
large-row versions and4GiB/40million-parameter budgets to the same three source
phases and52249600 planned identities from PR239. It retains the original
feature cap4 and phase row laws; it is not the two-feature delivery fixture.
The plan remains lazy and may report individual architecture/resource refusals.
It does not promise that every draw from an unbounded source hyperprior fits a
fixed machine budget, nor that the full campaign has been generated.
