# Fresh source construction before quality rejection

The public `generation.source_quality_request` now selects the explicit
`source-quality-retry-r0-v2` contract when its source has a supported
`GraphConstruction`. Version1 request bytes and its fixed-source lifecycle stay
unchanged. This closes a bounded fresh-source/filter composition, not a full
Kumo or Attic paper prior.

Each original task ID and attempt receives separate addressed construction and
row seeds. Rejected candidates retain their full source construction, raw draw
custody, quality reason, selected columns and eligible frozen OOB forest. A new
attempt builds new mechanisms; matching an archived attempt does not refit those
mechanisms or its OOB forest. Exhaustion and unexpected errors keep the earlier
explicit nonacceptance/abort behavior.

## Admitted compositions

- `sampled-converted` uses the frozen converted decoder from #250, including
  categorical converters and learned node/root functions supported by that
  decoder. The declared source request and all four initial construction RNG
  states are checked against the effective per-attempt construction seed. Matching
  compares the complete emitted record, including execution metadata; it is not
  a migration guarantee across backend/version annotations.
- The initial `sampled-native` adapter covered only linear, quadratic and GP-RFF
  primitives. The [frozen native follow-up](issue-28-frozen-native-quality.md) now
  admits the full existing function catalog and native-parent composition without
  refitting archived learned functions. Native-vector remains a separate lifecycle.
  The earlier retained example uses native categorical softmax with Dirichlet
  frequencies; its exact paper joint hyperprior remains separately qualified.
- A retained `OrderedObservationRequest` runs after raw construction and before
  the quality gate. Replay reconstructs the frozen raw source, reapplies the
  declared ordered observation algebra, and compares its entire record. Original
  observation truth, target changes, source binding and identities are preserved.
  The quality annotation is bound by the outer generation request separately.
  This is the seam for relabel-before-filter composition; the prefix fixture
  checks literal target flips and feature scaling, not every later relabel family.
- Quality requires finite observed inputs. Missingness therefore needs an admitted
  imputation stage before this gate. Other observation request types are refused.

## Version2 physical column projection remains explicit

An accepted observed candidate with constant columns cannot be sliced without a
retained projection stage that also updates its observation schema, masks and
truth. This version aborts with `quality-aborted-projection-v2`, retaining the
current candidate and all preceding rejected attempts. It does not silently
reroll, return a wrongly shaped observed task or count that candidate as delivered.
The ordinary archive matcher refuses this unprojected candidate. Resume verifies
the failure sidecar, including its request, current candidate and frozen prefix;
missing or modified evidence refuses resume.

Unobserved candidates still use version1's supported column removal and posterior
clearing. Fully observed candidates that need no removal preserve their complete
observation custody. A lossy projection stage and arbitrary backend-error redraw
remain concrete lifecycle gaps, not undisclosed source laws.

The separate [v3 projection contract](issue-28-quality-column-projection.md)
closes this operation when `project_observed_columns=True`; version2 retains its
historical refusal.

## Reproduction and evidence

`configs/generation/quality-dynamic-{converted,native,observed,projection-refusal}.json`
freeze seed202, retry seed73 and task0 before generation. Run:

```bash
python scripts/inspect_quality_dynamic.py --output /tmp/fresh-dynamic-quality
```

The script retains all archives and the expected refusal sidecar, checks saved
versus online records/tensors and resume, and records zero training acknowledgments.
The compact receipt at `docs/research/source-quality-dynamic/receipt.json` binds
those files and the executed sources by SHA256. These tiny configurations exercise
custody and source policy behavior; they are not evidence of downstream usefulness.
OOB source selection uses full-table labels, not a context-only learning probe.

Public tests additionally fault learned converted materializers and the OOB fitter
during archive matching, reject a changed construction seed, compare independent
construction RNG states across two rejected attempts, verify literal observed
feature/target changes, and refuse a missing projection-failure sidecar.
