# Review of the 10k to 15k follow-up

Two independent read-only reviews returned **REJECT** on the working
draft before qualification. The reviewers inspected source and plans.
They did not run training, examine private tables or certify the changes
described below. These are the author's dispositions. The
[study plan](extension-plan.md) and [monitoring plan](monitoring-plan.md)
precede the new accelerator measurements.

## Standards

Four findings concerned execution authority, publishing a premature
decision, weight identity and random streams.

* The normal production deployment path in ADR 0004 remains unchanged.
  This limited research screen uses the operator's explicit authorization
  for a separate capped Modal test. The dry preview, personal profile
  check, restricted source archive, private synthetic inputs, single
  execution lease and [locked ledger](../../../scripts/architecture35/budget.py)
  cover this experiment. Nothing here authorizes a production run,
  a credential change or another budget.
* The [report builder](../../../scripts/architecture35/report.py)
  verifies the opening and the 15k safety review before ranking. It
  publishes the entire directory only after replay succeeds. A test
  injects failure after writing a provisional decision and checks that
  no release exists.
* The [query isolation check](isolation.py) matches the reconstructed
  model weights against the released fingerprint before inference.
  Rerunning the stronger check on the 10k inputs reproduced all 18
  [original rows](medium/isolation.csv) byte for byte.
* The [episode reader](../../../src/r0/modules/comparison/lib/arena.py)
  receives distinct support and query generators. The [fixed synthetic
  panel](../../../scripts/graph_supply/fixed_probe.py) receives a
  generator for each draw. Input values and split identities are sealed.

The four additional design observations concerned duplicate collapse
checks, repeated selection between archive versions, recovery flags
and indirect imports. Runtime checks, recovery and replay now share
one validator. The regression recovery code imports the inventory
reader directly. The version selector remains explicit at archive
boundaries for earlier runs. Existing recovery flags remain mutually
exclusive, with a test that requires an explicit third recovery after
two damaged states.

## Spec

The review identified three incomplete requirements, four implementation
errors and one additional descriptive comparison.

| Concern | Change or remaining limit |
|---|---|
| A full campaign could use a synthetic-only callback. | An allocated campaign requires a reviewer on creation and recovery. Transfer requires the fixed monitoring protocol and verified final weights. Small diagnostics can still use their earlier callbacks. |
| A continuation retained only one full checkpoint. | Keep current, previous and older complete recovery states with optimizer, counters, RNG and the ordered synthetic history. Opening and midpoint weights are additional files. Preserve all reviewed endpoints separately. |
| Scores for shorter contexts were missing. | The full review now reports mean relative loss separately for datasets at the cap and those with fewer rows. Recombine both groups and check against the three task totals. |
| Funding could become stale. | Under lock, require the latest survey and preserve enough reservations to complete all six projected runs, even when resuming an interrupted cell. A different survey cannot replace one already used by the training jobs. |
| The decision appeared before the safety check. | See the release check above. The ranked endpoint is fixed. An earlier low development loss cannot replace it. |
| An exception looked like a timeout. | A training failure invalidates the segment even after a successful save. Only a normal early stop or an explicit supervisor deadline can supply a verified continuation. |
| The fallback selected alternating positions. | The first and second halves now receive disjoint windows as specified, including odd-sized cells. The actual draw filled all 10,000 positions from distinct sources and never entered the fallback. |
| Extra historical contrasts. | Keep the previously requested official TabICLv2 and earlier paper-width results as context in [endpoint analysis](../../../scripts/architecture35/endpoints.py). Neither participates in the promotion decision. |

The focused checks cover [funding and failed releases](../../../tests/model/test_safety35.py),
[replacement windows](../../../tests/model/test_extension_draw35.py),
[paired campaigns](../../../tests/generation/test_graph_supply_input_receipts.py)
and [monitoring and recovery](../../../tests/generation/test_graph_validation_gates.py).
Run the [replay](extension-replay.md) to check the private sources and
the aggregate evidence separately. A CPU fixture cannot establish
the quality of a trained model or A100 throughput.
