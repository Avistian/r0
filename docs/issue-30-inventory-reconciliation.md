# Complete inventory accounting, with acceptance still qualified

This ledger accounts for all **723 distinct original records** at main
`4a5083cb604c0276b1cf0eb6a2ada02cc152f577`. These are tracking records, including
140 specification anchors, not 723 independent algorithms. Original option,
source, notes and disposition remain authoritative in the eight unchanged
`0028-source-options-*.json` files; their exact SHA256 values are retained in the
[summary](research/issue-30-reconciliation/summary.json). Each generated row keeps
the concrete requirement and its original stable ID and disposition.

This completes accounting, **not semantic acceptance**. The ledger does not
turn a document reference, existing module, successful test or inspected path
into proof that an option is implemented correctly. All final acceptances remain
PENDING. The initial snapshot had 712 REVIEW_REQUIRED records and 11 UNKNOWN_SOURCE_LAW
records. Explicit scoped evidence updates are counted separately in the summary.
Review-required does not mean missing code: existing evidence must be reconciled
against the exact requirement before claiming closure or adding duplicate code.

## What the row fields mean

- `navigation_only`: exact-ID mentions in existing #28 documentation. These are
  search aids, not extracted implementation judgments. Locations refer to the
  immutable `4a5083c` baseline, not potentially shifted lines in a later checkout. ID ranges are not silently
  expanded; rows without pointers can still have existing implementations.
- `main_documented_component`: the existing 63-row tree delivery mapping, retaining
  its historical qualifications verbatim. This is a documented component claim,
  not new exact-head verification or full source-prior acceptance.
- `proposed_tree_component`: the separately retained #159 tree dispositions at
  `eec730868ca092cf4f7152fd5a88a89f157e063a`. These proposals are not in main.
  The 90-cell finite CPU evidence in #157 is an input to tree-side compatibility,
  not whole F1/M2 source-mixture or production acceptance.
- `proposed_pfn_components`: exact IDs supplied by the causal/network owner for
  #146/#149/#158/#160/#162. Affine-round Beta and pinned integer-bin Beta remain
  different laws. Gaussian initialization, masks and Gamma capabilities do not
  close full selected BNN profiles, GP Gamma-law parity or source RNG trajectories.
- `owners`: issues responsible for reconciliation. Joint/specification records
  retain joint owners. For OUTSIDE_28, #30 owns routing review: the original label
  does not establish that a requirement is outside #30. It does not authorize
  real-data tuning, TabPFN-based selection, image priors or unrelated learner work.

`RECONCILE_EXACT_REQUIREMENT` means inspect that row's concrete construction,
source law and version, implementation, replay, supported types/compositions and
independent numerical evidence. Record any missing construction as an actionable
implementation gap under its named owner. Preserve reference/adaptation differences.
`QUALIFY_EXPLICIT_ADAPTATION` means preserve UNKNOWN source law, implement or
qualify an explicitly named r0 reconstruction where allowed, and never invent
undisclosed peer settings. Neither action can be satisfied by link existence.

## Remaining acceptance work

A complete semantic pass is still required; this ledger does not conceal that
work behind a completion percentage. Paper-to-runnable-config evidence, finite
compatibility, useful-difficulty response, context-only readiness, and offline /
on-the-fly delivery witnesses must attach to these requirements with their actual
scope. Local evidence does not establish hosted/GPU/100M throughput, downstream
benefit or training consumption. Those remain NOT_RUN/NOT_MEASURED.

The authored source inventory is unchanged. The tree proposal snapshot is under
20 KB and retains its exact content for review; it is not installed over the
main crosswalk owned by #29. Proposed source PRs are references only and require
normal review and integration. No PR is merged and no issue is closed here.

## Reproduction and mechanical verification

Run `python scripts/reconcile_generator_inventory.py --check` to verify every
retained generated record against the source inventory and explicit retained proposal, baseline-tree and
navigation snapshots. Snapshot hashes are retained in the summary. Run without `--check` to regenerate the bounded files.
The script checks exactly 723 unique inventory IDs and compares the full retained
outputs; its success is an accounting check, never a semantic/source acceptance.

Reviewers can inspect the original record alongside its generated requirement,
then follow its qualified component evidence. The summary retains original
counts: 406 REQUIRED_28, 140 anchors, 115 INTERFACE_30, 15 INTERFACE_29_30,
11 UNDISCLOSED, 16 OUTSIDE_28, 10 SHARED_27_28, seven INTERFACE_39 and three
INTERFACE_30_39 records. No option is dropped or silently deferred.

The checker deliberately does not rescan current documentation or read the current
tree crosswalk. Merging #159 or later audit documentation therefore does not
rewrite earlier main/proposed claims or regenerate 18 record files. Navigation
snapshots and the main-tree snapshot are frozen at `4a5083c`; the proposed tree
snapshot is frozen at `eec7308`. Updating those inputs is an explicit reviewed
reconciliation, not an automatic promotion to main evidence. For an immutable
navigation link use `https://github.com/Avistian/r0/blob/4a5083cb604c0276b1cf0eb6a2ada02cc152f577/<path>#L<line>`.

## Scoped semantic evidence increments

`semantic-claims-*.json` retains explicitly reviewed author-evidence packets by
inventory ID, source PR and immutable commit. This is separate from navigation
pointers. Rows with such a packet become `SCOPED_EVIDENCE_PROPOSED`; they do not
become complete or source-equivalent. Every claim must say
`inventory_row_complete: false`, retain its precise scope and list remaining work.
Unknown source laws remain UNKNOWN even if a useful r0 component has evidence.
The current noise packet is #171 at `3a30096`, with five bounded claims for
P1.net.05/.06, PFN.function.08 and TA.intervention.05/.08. Its independent numerical
oracle was executed by the author; that is not independent reviewer acceptance.
The #173 activation packet at `807c961` adds 27 scoped ACT equation claims with
108 scalar/vector float32/64 checks. Each original field is retained; `status` is
additionally normalized to `claim_status`. Its rank, step/heaviside-at-zero and
authored smooth-ReLU parameter qualifications remain explicit. This is new
inspectable evidence for existing components, not 27 new algorithms.

The `record-partition.json` snapshot fixes the inventory IDs in each output chunk.
Adding an explicit semantic packet changes only affected rows and the summary,
rather than shifting every subsequent chunk. An oversized chunk fails visibly
and requires an explicit local repartition; records are never silently dropped.
