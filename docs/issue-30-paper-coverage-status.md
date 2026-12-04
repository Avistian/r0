# Cross-family paper coverage and concrete implementation gaps

This replaces unspecified review placeholders for **all 133 original records**
whose dispositions are `INTERFACE_30`, `INTERFACE_29_30` or `INTERFACE_30_39`.
Every original ID, option, source section, disposition and note is retained verbatim
inside the [records](research/issue-30-paper-status/records-01.json), continuing
through `records-14.json`. The [summary](research/issue-30-paper-status/summary.json)
contains original inventory hashes. This is the cross-family part of the 723-row
inventory; causal/network and tree owners supply their corresponding semantics.

Baseline production code is `4a5083c`. Proposed changes are explicitly identified
by PR and commit rather than described as merged. This is a dated working backlog,
updated when concrete feature PRs and evidence change a row.

## What the status means

- **implemented_verified:** the named component has inspected bounded arithmetic,
  replay or source-specific delivery evidence. The row states the verified scope;
  it does not certify every parameter or a complete paper generator.
- **implemented_unverified:** actual public primitives exist, but the exact source
  assembly, fit scope, sampling law or retained proof is incomplete. Related
  functionality is not silently treated as full equivalence.
- **missing:** the requested operator/profile or exact lifecycle is absent, even
  when related generic primitives exist. The remaining requirement is actionable.
- **source_undisclosed:** the specified source does not identify a required law.
  An explicit authored adaptation can be implemented without inventing that law.

There are 85 verified components, 33 unverified bindings/proofs, 13 missing
operators/profiles and two source-undisclosed contracts in this slice. These are
requirements, not 133 distinct generators, and not a completion percentage.
Paper names and pinned sections resolve through the
[source register](research/0028-source-option-inventory.md).

| Paper | Verified component | Unverified binding/proof | Missing operator/profile | Source undisclosed |
| --- | ---: | ---: | ---: | ---: |
| TabPFN | 1 | 6 | 1 | 0 |
| TabPFN v2 | 2 | 1 | 0 | 0 |
| TabICL | 3 | 1 | 0 | 0 |
| Mitra | 2 | 1 | 0 | 0 |
| LimiX | 0 | 4 | 2 | 1 |
| TabForestPFN | 5 | 0 | 0 | 1 |
| O’Prior | 54 | 4 | 0 | 0 |
| TAFFY | 0 | 0 | 5 | 0 |
| TabICLv2 | 0 | 3 | 0 | 0 |
| Mitra v2 | 7 | 4 | 0 | 0 |
| LimiX-2 | 4 | 3 | 1 | 0 |
| TabAbax | 0 | 2 | 0 | 0 |
| KernelSynth | 5 | 3 | 1 | 0 |
| GraphSCM | 2 | 1 | 0 | 0 |
| TabPFN 3.5 | 0 | 0 | 1 | 0 |
| TabPFN v3 | 0 | 0 | 2 | 0 |

## Concrete work now assigned

- Issue30: subgroup observation draws/effects/volatility, synthetic label-conditioned
  support shortcuts, support-only quantile/rank target conversion, named realism
  bundles, and linear/cosine curricula. Entropy selection is proposed in
  [#184](https://github.com/Avistian/r0/pull/184), with independent retained scores
  and actual saved/online delivery.
- Root: Leiden/Louvain selection and TAFFY reweighting, KL-strength calibration
  and environment support/query assembly.
- Issue29: L1 graph-aware/solvability and L2 descriptor-based selection, with
  source-undisclosed settings retained as explicit authored parameters.
- Issue28: P1 feature-index rotation and KernelSynth target recomputation policy.
- Neighbor #39: temporal/grouped-shift and dynamic-SCM requirements. An IID affine
  query transform is not a substitute for these semantics.

The support-only class adapter is a real fit-scope gap: independent-population
`ClassFrequencyRecipe` and full-batch I1 class conversion do not close OP36/37.
Conversely, old missing-feature claims for I1 MLP/tree 70/30 source composition,
ordered observation sequences, generic categorical mixtures and basic diversity
selection are superseded by actual public implementations.

O’Prior's shortcut is a declared synthetic label-conditioned generative stress law
with support-only normalization, not learner preprocessing or selection feedback.
Its query-label-conditioned equation must be explicit; no full leakage-safe-source
claim is inferred from the paper's broader prose. No TabPFN predictions are used.

F1 outer mixture weights and selector semantics remain undisclosed. M2's proposed
classification-only seven-role contract retains published weights, but those
weights do not establish caller component-profile equivalence. Source-specific
paper configurations remain distinct from authored mixtures and bounded fixtures.

## Review and validation

Public controls and fit scopes were inspected alongside older implementation
notes, the source register, named tests and retained evidence packets. New keyword
matches or resolving file paths do not change semantic status. Some existing
proof is historical; a bounded component witness never implies source-law,
scientific, hosted, GPU or 100M qualification.

```sh
python scripts/run_check.py python scripts/check_cross_family_paper_status.py
```

The checker enforces exact original requirement preservation, unique complete
133-row accounting and local-reference validity. It does **not** certify the
semantic claims; those remain reviewer-visible scoped judgments.

## Corrections and delivered follow-ups

Direct code inspection corrected OP.observation.36: the existing class-frequency
wrapper already has a support-only fitting policy. Its empirical-quantile
capability is verified within its named adaptation; no new wrapper is required.
PR191 supplies the six subgroup regression components with explicit Gaussian
projection/volatility choices and reserved-column binding. These are proposed
changes, not merged source-profile equivalence.

PR189 supplies scoped community selectors, PR206 adds the genuinely separate
support-rank conversion mode, and PR202 supplies the explicit synthetic shortcut
law across regression and classification with original-probability custody. Exact
source defaults and full family assembly remain qualified in each row.

Existing operator proof has now been reconciled rather than treated as absent: 208
unchanged existing tests were replayed on the main production baseline, after
inspection of literal formulas, support-fit indices and saved-task documentation.
The [receipt](research/issue-30-paper-status/existing-operator-proof.json) records
exact test hashes and scope. This promotes verified conditional components only;
source hyperpriors, unknown laws and full assembly remain explicit. PR210/211
add named profiles and batch-index schedules, with separate whole-profile mixture
and range interpolation modes.
