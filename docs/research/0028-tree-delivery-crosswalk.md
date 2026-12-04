# Tree and fitting inventory crosswalk

Reviewed implementation baseline: `4a5083cb604c0276b1cf0eb6a2ada02cc152f577`.
This consolidates the tree/fitting portion of the existing atomic delivery and
source-specific audits. It adds no scope exclusions and makes no full-paper or
whole-issue completion claim.

- [Atomic records](0028-tree-delivery-crosswalk.json): 63 individually identified
  inventory records, with component status, evidence bundle and qualification.
- [Evidence bundles](0028-tree-delivery-bundles.json): concrete source files,
  public entry points, check files, contracts and available CLI examples.
- [Original inventory](0028-source-option-inventory.md): the authoritative union
  of 583 source/extension/disposition records and 140 specification anchors.

There are 60 component/adaptation mappings and three pending composition dispositions in this slice.
These are records, not distinct algorithms, completed requirements or a coverage
percentage. The other 660 inventory records are **NOT_AUDITED by this crosswalk**;
that does not imply their implementations are absent. Existing source-specific
audits remain applicable. In particular, the original `SCOPED` and `PARTIAL`
qualifications are not promoted to full acceptance by a component mapping here.

`component_state=IMPLEMENTED` means the named reusable operation or explicitly
qualified adaptation is present at the baseline. `final_acceptance=PENDING`
means its complete required composition, source-law, saved evidence, resource and
final-head acceptance has not been established by this index. Check-file links
identify relevant assertions; they are not fresh test results. Empty example
lists identify missing standalone examples in this bundle, not proof that none
exist elsewhere. The running full suites do not establish every source option.

## Concrete unresolved dispositions

| ID | What remains unresolved |
| --- | --- |
| I1.code.14 | **Explicit safe adaptation:** finite-input rejection implements the accepted inventory note and existing TabICL audit. Historical NaN-to-zero remains unimplemented; the adaptation does not claim source equivalence or final acceptance. |
| I1.boundary.01 | A [saved 70/30 neural/forest finite-quota example](../issue-30-population-fit-coverage.md) exists. Its RF/ET components and deterministic quotas do not establish the exact source components or IID selector law. |
| F1.boundary.06 | TabForestRecipe and the [finite backend matrix](../issue-29-backend-compatibility.md) supply tree-side inputs. The intended synthetic companion profile and source-qualified outer mixture remain unverified. TabPFN predictions must never become generator targets. |
| M2.outer.06 | Tree-side fitted/direct APIs and finite compatibility are available. [PR #154](https://github.com/Avistian/r0/pull/154) proposes the named seven-role classification mixture with published weights; caller profile equivalence remains NOT_VERIFIED and integration/whole-source acceptance remains PENDING. |

These are generator/source-disposition items. They have not been moved to UI issue
#126. Nor does this list replace the other open items in the
[completion audit](../generator-completion-audit.md), such as observation
composition, campaign coverage, feedback policies, diversity and 100M resource
qualification.

## Verification of the index

Every ID resolves to exactly one original inventory record; every evidence bundle
path resolves in this branch. The current index preserves all 63 IDs, and all
`final_acceptance` values remain PENDING. I1.code.14 changes only its explicit
adaptation disposition, consistent with the original inventory note and existing
TabICL audit. No research inventory record was edited or removed.

The earlier ignored crosswalk packet fingerprints its historical baseline; it
must not be treated as hashes of this revision. The new compatibility report
retains its own source/version/verifier identities and a documented command that
reconstructs raw arrays, graphs, archive replay and packet hashes. Path validation
is not numerical verification or source equivalence.

The other 660 records remain outside this tree slice. Issue #30 owns the complete
cross-family reconciliation and outer-mixture qualification. These boundaries
remain generator work, not a transfer to UI issue #126.

## Scoped acceptance update

[Operation-level acceptance groups](0028-tree-scoped-acceptance.json) now record
VERIFIED versus IMPLEMENTED operations with precise evidence scopes for every
original ID. [The current closure checklist](../issue-29-closure-checklist.md)
identifies concrete remaining reporting and composition work. The original
`final_acceptance=PENDING` field concerns complete source/composition acceptance;
it must not be interpreted as all reusable operations being unverified.
