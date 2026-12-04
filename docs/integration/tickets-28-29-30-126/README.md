# Tickets 28, 29, 30 and 126: delivery to main

The historical PR chains frequently targeted feature branches. GitHub's MERGED
state therefore did not establish delivery to main. This consolidation joins
`review/explorer126-through345` (f16a1aec), main (5bcc7ca9),
`docs/ticket-closure-delivery` and `docs/joint-observation-acceptance`.
The latter two supply four otherwise stranded evidence/documentation commits.

## Branch audit

The numbered JSON files account for 571 local and remote refs selected by the
published PR inventory (#125 onward), ticket names, or generator/Beta names.
The source checkout and surviving worktrees were inspected; only the original
checkout and this integration worktree existed. The original checkout's modified
CONTEXT.md and untracked specs/roadmap drafts were preserved.

- ANCESTOR: the recorded tip is in the consolidated history.
- PATCH_EQUIVALENT: non-merge changes have identical stable Git patch IDs in the
  consolidated history; extra GitHub merge commits do not add another feature.
- SUPERSEDED: the original was rebased with integration conflict resolutions or
  replaced by a later implementation. Each original maps to its replacement.
  Matching titles alone were not the check: added/deleted lines were compared.
  Differences retain combined dispatch/export wiring, extracted validation helpers,
  current decoder names, and later implemented family combinations.

Two November 27 status edits describe then-pending work superseded by later
integration status. The parked #126 typed-parent patch is delivered by PR298 with
smaller admitted examples and stronger saved/replayed identity checks. The original
Gamma patch is present with the combined Beta-dropout decoder naming. Older branch
names are retained for traceability; they are not competing delivery destinations.

## Merge resolutions

Retained the newer generator/inspection dispatches, public exports, typed-parent
and sampled-XGBoost controls, and expanded fast-suite cases. Preserved main's
additional verification tools, contracts, seed atlas and CI receipts. The tree
status documents retain later completed evidence and main's finite-score wording.
No protected evaluation files changed.

## Verification

Results are recorded in verification.md. Historical imported evidence remains
scoped to its original source and is not presented as a fresh run here. Local
browser/backend checks do not establish hosted Colab acceptance or downstream
training benefit.

All future PRs target main, as recorded in AGENTS.md.
