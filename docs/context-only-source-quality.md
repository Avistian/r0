# Context-only quality selection

Use `SourceQualityPolicy(profile="op", require_class_match=False,
version="source-quality-policy-context-v2")` with `source_quality_request`
when quality-selected tasks will feed training. The same version works for
`a1` and `kumo`; this is an explicitly named r0 adaptation, not the paper's
whole-table selection law.

The policy removes constant features, checks label variation/balance, and
fits its optional frozen OOB signal diagnostic using **context rows only**.
Changing finite query labels cannot change the decision or frozen diagnostic.
Finite-array and complete-split validation still covers the entire artifact.
Small contexts can fail the structural or signal checks; the policy never
borrows query labels to rescue them. Acceptance is a selection decision, not
proof of downstream training benefit or a prescribed difficulty threshold.

The default `source-quality-policy-r0-v1` remains available for source-law
inspection and byte-compatible replay. It may inspect query labels.
`OnlineDatasetStream` and `OnlineCoverageStream` refuse training acknowledgments
for these legacy quality-selected tasks; check `item.training_eligible` before
executing a model update. These tasks can still be saved, inspected,
replayed, and acknowledged with `used_for_training=False`. A refused training
acknowledgment leaves the current item and cursor unchanged. Source-accepted
counts and training-consumed counts remain separate.

For saved datasets, retain the request alongside the archives and use the
context-v2 policy for training runs. An old archive does not become eligible
by renaming its policy: complete frozen evidence must replay under that policy.
Unfiltered recipes retain their existing behavior. This change covers the
`source_quality_request` wrapper; the separate legacy TabICL retry selection
requires its own context-only adaptation.
