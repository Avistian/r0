# M2 classification outer contract

`generation.mitra_v2_classification_request` binds seven explicit
`M2ComponentBinding(role, request, profile_id, source_reference, limitations)`
values to the classification mixture in [Mitra v2 §2.2, Table 2](https://arxiv.org/html/2609.04540v1#S2.T2).
Roles and integer weights are `base-scm:35`, `hybrid-scm:35`,
`decision-tree:6`, `extra-trees:6`, `gradient-boosting:6`, `random-forest:6`,
and `direct-random-forest:6`. One existing task-addressed categorical draw chooses
one generator for the whole table. This is neither an exact campaign quota nor
within-table hybrid mechanism selection. Failures do not resample the family.

All component profiles are **caller-declared-unverified**. There are deliberately
no default paper profiles. Every binding must carry a nonempty limitation and
source reference. Backend identity is checked for standalone `MitraRecipe`
DT/ExtraTrees/GBDT/RF requests and `DirectForestRecipe`; classification is required.
SCM bindings accept authored functional/network graphs or existing network,
network-authored, and network-innovations constructions with inspectable
classification controls. That establishes only structural graph identity: it does
not verify the Base SCM or Hybrid SCM hyperprior, portfolio, calibration, or
lifecycle. Dynamic placeholder requests and arbitrary component samplers are
rejected rather than misclassified from their transport header.

The returned ordinary `RunRequest` uses the existing categorical runner, CLI
JSON request decoder, coverage planner, online path, archive and resume matcher.
`require_fresh=True` retains the existing fresh-mechanism check; callers using
an authored frozen SCM must explicitly use `False`. No components are fitted at
planning, request decoding, selection, or archive inspection. Only the selected
fresh component is fitted during generation.

The new version retains the complete policy and caller declarations in each
selection receipt, bounded by the existing 1 MiB construction limit. Its digest
binds provenance and requests; replay checks the exact integer selector. This is
an integrity check, not authentication or scientific verification. As with the
generic selector, complete component-to-output matching belongs to the run
manifest; the standalone receipt is not a proof that an arbitrary declared
profile was reproduced. The source specifies weights, not r0's NumPy PCG64
addressing or byte identity. Existing generic categorical controls and receipts
are unchanged.

This closes the named outer-law fixture only. Seven source-equivalent component
profiles and scientific benefit remain **NOT_MEASURED / NOT_ESTABLISHED**. F1
outer weights remain **UNKNOWN**; the separately documented I1 lifecycle
qualification is unchanged.

## Existing inspection gap

Public `priors.explain_generation` does not currently route standalone
`RealizedMitraRecipe` outputs to an inspector: `generation_graph.py` falls through
to `card["version"]`, but that source card has no `version`. This also fails on
the raw component without any outer envelope. The named fixture does not repair
that existing issue #30 gap. Saved-task loading, retained recipe decoding,
regeneration and resume are tested without backend fitting; those checks are not
a claim that public graph inspection supports every component.
