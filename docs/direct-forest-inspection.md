# Standalone direct-forest inspection

`priors.explain_generation(task, original_row_indices)` now handles saved
`RealizedDirectForestRecipe` tasks directly. Previously they reached the generic
mechanism inspector and failed because their mechanism card has no generic
`version` field. The new report includes original feature rows, each tree's
visited paths and literal split/leaf records, emitted member values, aggregation,
and context/query assignment. Repeated and reordered requested rows retain their
original identities for both frozen-function and fresh-forest-per-row lifetimes.

The reported zero signal/target replay errors follow from exact full-table replay
equality; they are not an independent downstream predictive oracle.

The complete original task is reconstructed and validated before selecting display
rows. This binds source/episode identity, metadata, classes/schema, split indices,
every input/target/score cell, dtype/layout/device/gradient status, absent
probabilities and absence of unexpected observation state. The source's actual
two-field CPU execution header remains valid; no GP-style environment header is
invented. Duplicate JSON keys and numeric type aliases are refused.

Row-owned forests are traversed over the full original population before the
bounded 1..16-row view is selected. This avoids assigning a selected row to the
wrong forest. Whole-forest inspection is supported; an explicit component request
is refused. Column previews retain the existing maximum of32 columns.

Four public saved-archive cases reproduce the original failure and then pass:
regression/multiclass × frozen/per-row lifetime. Independent scalar traversals
check every reported path and member value for original rows15,0,15. Additional
checks reject changes outside the inspected rows, dtype aliases, forged metadata,
extra probabilities, invalid display rows and insufficient resource limits.
The retained focused run passes33 cases, including11 existing direct task tests.

This change supplies standalone inspection and a strict helper for the separate
ordered-observation follow-up. It does not claim that generic or quality-selected
posterior probabilities are available, or alter generation, archive formats,
source priors or row-lifetime semantics. Combined-head required verification is
pending the parent integration check; branch-local focused/static checks are
reported separately in the PR.
