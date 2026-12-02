# Retained column projection after source quality selection

`ColumnProjectionObservationStage(ColumnProjectionPlan((2, 0)))` is an explicit,
terminal-only ordered observation stage. Indices must be unique and within the
current table width; empty projection, duplicate columns, multiple projections
and any later stage are refused. This avoids silently reinterpreting downstream
stage indices. Every explicit projection conservatively clears exposed probabilities, including
a full-width permutation. This avoids carrying an earlier source posterior through
lossy observations whose conditional has not been derived.

Inputs, declared feature schema, missing mask and missingness probabilities are
projected together. Current targets, scores, row/split identities and class
vocabulary are retained. The complete original source inputs, targets and
probabilities remain privileged observation truth. Replay validates both the full
source and every ordered stage; restoring the source recovers the original width.
Admission accounts for that original width before allocating replay buffers,
even when only one visible column remains. Inspection receipts expose the exact
mapping and source width.
The public append helper refuses already quality-wrapped tasks rather than dropping
their request-bound receipt; the quality lifecycle applies projection before
attaching that receipt.

## Quality composition

Pass `project_observed_columns=True` to `generation.source_quality_request` for
the explicit `source-quality-retry-r0-v3` contract. The source must have a supported
dynamic construction. For every accepted observed candidate, the wrapper appends the terminal projection
after the original observations, including an identity projection if all columns
remain. Its target is not recomputed from the reduced table. The original
attempt retains its complete pre-projection observation record, while the emitted
task retains the appended projection and outer request-bound quality receipt.

The raw mechanism and OOB forest are not refitted during this replay. Appending
re-evaluates retained deterministic observation algebra, including target changes,
with the same stage coordinates. Existing source/observation budgets and the
64-stage limit remain enforced. If projection cannot be admitted, the failed
output retains the current accepted-but-undeliverable candidate and every earlier
rejected attempt; it does not reroll or report delivery success.

Version1 fixed-source behavior and version2's explicit projection refusal are
unchanged. The historical refusal packet remains alongside this new opt-in; its
failure is not overwritten by the successful follow-up. This closes physical
projection for the admitted dynamic/ordered composition, not arbitrary source
wrappers, undisclosed paper joint laws or backend-error retry semantics.

## Fixed retained example

`configs/generation/quality-projected-converted-cpu.json` uses the same source,
seed202, retry seed73 and task0 as the version2 refusal control. It generates a
32-by-2 mixed categorical/continuous source, applies the authored target flip
and makes the continuous feature constant, then retains only categorical column0.
The output is 32-by-1, with the original 32-by-2 truth and original probabilities
retained privately, unchanged flipped labels, and no exposed posterior.

```bash
python scripts/inspect_quality_projection.py --output /tmp/fresh-quality-projection
```

The compact receipt at `docs/research/source-quality-projection/receipt.json`
binds the executed source files, config and archive. Saved and online tensors and
records agree, resume generates nothing, and training acknowledgments remain zero.
Source-filter acceptance is not evidence of downstream usefulness.

Tests independently check literal column ordering, mask probabilities, vocabulary,
full-width posterior omission, source restoration, malformed controls, raw-width
workspace refusal, archived tensor tampering, frozen converted replay, and retained
current-candidate refusal when appending would exceed the stage limit.

The retained packet was executed before the final guard refusing an already
quality-wrapped input and the extension of omission to full-width projections. Its executed source hashes are retained
unchanged; the final public test checks that added refusal. The successful v3
lifecycle calls the helper before attaching quality custody.

Old v1/v2 observation replay and exhausted/notaccepted final sources remain
historical. Legacy probability values can describe retained source semantics rather than
conditionals given only the observed feature table. General observed-feature
posterior computation is `NOT_IMPLEMENTED`; all accepted observed v3 outputs
conservatively omit these values.

The final runtime also passes request-bound frozen replay of that retained archive,
without fresh source generation; separate final-validation hashes are included
in the receipt rather than rewriting the original executed identities.
