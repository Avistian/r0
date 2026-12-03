# Fast default tests and exhaustive workflows

`make test` runs the fast manifests. `make check` runs static checks first, then
that same default suite. `make test-all` / `make check-all` run the exhaustive
shards without these manifest exclusions. Production behavior and the four test
implementations are unchanged.

The default suite now leaves these complete multi-step workflows to exhaustive
runs:

| Exhaustive case | Fast checks retained or added |
| --- | --- |
| CLI adaptive round interruption/recovery | CLI validation/refusal plus literal deficit update, exploration cap, wrong-parent and tampered-feedback checks |
| CLI curriculum generate/inspect/resume | CLI bounded-shard admission plus phase order, global IDs, manifest replay and quota/floor rules |
| CLI cost-policy generate/inspect/resume | CLI validation/refusal plus equal-compute allocation, task floors, exact replay and hierarchical share arithmetic |
| Complete offline five-predictor comparison | Predictor context-only/invariance matrix, literal metrics, cache identity/tampering, partial results and malformed external output |

General CLI dataset generation/save/reload/resume and mixture generation remain
in the default suite, as do the explorer's saved-generation regressions. Six
existing public arithmetic/provenance cases were added to the default manifests.
No test was deleted, weakened, or removed from exhaustive collection.

## Measured qualification

Source baseline: `99fa3c7ebe0cda6926c878a2c8201b4aa7bca011` with only the new
`tests/fast-suites/expensive-workflows.txt` selection applied.

- Before: all static gates and 4,102 tests passed; the default pytest run took
  316.20s (5m16s), with 1 skipped and 2 deselected. Other validation jobs competed
  during portions of that run, so it is not an uncontended speed benchmark.
- After: `make test` passes 4,104 tests in 265.32s (4m25s), with 1 skipped and 6
  deselected. The six added witnesses also pass separately. This establishes the
  measured default-suite target on this local environment; it does not attribute
  the complete timing difference solely to selection or promise timing under
  arbitrary machine load. Static-check time is not included in pytest time.

[Raw evidence](evidence/fast-default-budget/) preserves both complete outputs.
All four newly exhaustive workflows passed in the retained before run. Run any
one explicitly by its node ID in `tests/fast-suites/expensive-workflows.txt`, or
run the complete exhaustive target. Do not copy the default deselections into CI
shards or use default-suite success as a claim of exhaustive coverage.
