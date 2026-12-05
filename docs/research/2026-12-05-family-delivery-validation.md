# Dataset family delivery evidence

This work implements a shared dimension-binding layer over existing priors. It
is not an all-paper prior reproduction or a performance comparison.

## Behavioral evidence

- Regression tests first failed at the missing public family interface. The tests
  now exercise changing shapes, addressed replay, concurrent online generation,
  saved archives, tampered receipts, target dimensions, source-specific parent
  composition, numerical pipelines, typed converters, root/prototype/noise
  compositions, fitted trees, direct forests, observation wrappers and mixtures.
- The real Chromium walkthrough is retained as
  `scripts/explorer_family_walkthrough.mjs`. It runs against an isolated local
  explorer and checks the original explicit and sampled-geometry choices, network
  and forest families, feature/task edits, automatic graphs, recipe replay, Next
  and varying dimensions. Five cases produced nonempty graphs; four consecutive
  sampled shapes were 119×7, 79×3, 120×14 and 68×11. No browser exceptions occurred.
- Browser verification exposed a stale task-type display after forest generation.
  Family controls now use the realized view rather than guessing task fields from
  source-specific frozen recipe schemas.
- A separate RED/GREEN archive test retains an unpublished interrupted ZIP and
  verifies that subsequent preview/replay uses the published archive receipt.
- Source inspection authenticates the family policy before removing its wrapper
  receipt from an inspection copy. Strict forest inspectors still verify the
  complete underlying task. Family graphs run under the existing process guard.

## Coverage boundary

All 684 legacy construction entries were checked for binding availability without
construction-metadata errors. 373 have an automatic dimension-binding adapter;
311 require explicit source-specific bindings or retain authored fixed geometry.
This is a UI integration census, **not paper or distribution coverage**. It is not
a claim that all 684 entries were generated or that every combination is valid.

The 48 component starting points are editable prior assemblies, not the extent of
the family API. Existing constructor/recipe/observation contracts can be supplied
directly. Hyperprior laws and admission boundaries remain source-specific; an
oversized draw is refused, never clipped or silently retried. The bounded I2 test
explicitly selects a smaller graph/function envelope; it does not claim that the
full source envelope fits the default local memory cap.

Paper coverage and missing/undisclosed laws are recorded separately in
[paper-component coverage](2026-12-05-paper-component-coverage.md). In particular,
whole-prior equivalence, arbitrary Cartesian composition, and Lattice multi-output
support are not established. Downstream model benefit is NOT_MEASURED.

## Final checks and live refresh

- Final `make check`: PASS, 4,138 passed, 1 skipped, 6 deselected;
  retained output `/tmp/r0-family-final-check.log`.
- `make smoke` and `make eval-smoke`: BLOCKED by the repository CLI lacking
  `train` and `eval` commands respectively (both exit 2). These are not passing
  training or evaluation evidence.
- Live explorer on port 8765 restarted with current source. Browser confirmed
  default `family:graph/lin`, enabled feature/task controls, zero JavaScript
  exceptions, and successful reopening of the previous active archive.
  Evidence: `/tmp/r0-family-live-evidence/live-check.json` and
  `live-refreshed.png`.
- The default mixed graph proposal hit the configured aggregate memory limit.
  Its source law remains unchanged and available. Initial selection is now the
  lighter linear causal family; an actual default-shape draw produced 79 rows,
  9 features, and a 56-node graph. This is a startup usability choice, not a
  guarantee that all source-law draws fit the local resource budget.
