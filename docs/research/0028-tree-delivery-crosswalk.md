# Tree and fitting inventory crosswalk

Reviewed implementation baseline: `d2d6569616b960d73184b295d8322ec272dbd7f4`.
This consolidates the tree/fitting portion of the existing atomic delivery and
source-specific audits. It adds no scope exclusions and makes no full-paper or
whole-issue completion claim.

- [Atomic records](0028-tree-delivery-crosswalk.json): 63 individually identified
  inventory records, with component status, evidence bundle and qualification.
- [Evidence bundles](0028-tree-delivery-bundles.json): concrete source files,
  public entry points, check files, contracts and available CLI examples.
- [Original inventory](0028-source-option-inventory.md): the authoritative union
  of 583 source/extension/disposition records and 140 specification anchors.

There are 59 component mappings and four pending dispositions in this slice.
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
| I1.code.14 | Historical NaN-to-zero tree-input repair is not the training-ready finite-input rejection policy. Preserve the deliberate safe adaptation; resolve the historical reference behavior explicitly before claiming this source option complete. |
| I1.boundary.01 | Verify a saved 70/30 MLP/tree source-composition fixture, including component identities and lifecycles. A generic weighted-mixture API alone does not prove it. |
| F1.boundary.06 | Verify a saved TabPFN/forest outer-mixture fixture with the intended synthetic component recipe. TabPFN predictions must never become generator targets. |
| M2.outer.06 | Verify the named base/hybrid/tree composition and its source-qualified weights; generic family availability does not establish that recipe. |

These are generator/source-disposition items. They have not been moved to UI issue
#126. Nor does this list replace the other open items in the
[completion audit](../generator-completion-audit.md), such as observation
composition, campaign coverage, feedback policies, diversity and 100M resource
qualification.

## Verification of the index

Every ID resolves to exactly one original inventory record. Every bundle reference
resolves to a real repository file, and each referenced implementation, check,
contract and example is fingerprinted in the ignored audit packet
`docs/evidence/issue-28-tree-crosswalk/`. The packet retains the generator and
file hashes. These hashes pin the references used by the index, not numerical correctness or
paper equivalence. This review reconciles existing source-specific audits with
inspected core paths; it does not freshly re-audit every assertion in every linked
file. No research inventory record was edited or
removed, and no pending item was silently converted into a UI deferral.

The most useful next step is to extend this same record-by-record reconciliation
to the remaining source families and use the explicit gaps to drive implementation.
Do not turn every qualified source disclosure into a new invented algorithm.
