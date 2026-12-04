# Generator tickets 28, 29 and 30: final delivery

This delivery maps the implemented work and retained evidence to the ticket
requirements. Source-undisclosed laws stay qualified; optional general posterior
inference is outside the completion criteria. Changes are proposed in small PRs; they are not merged to main.

## Implementation and evidence

| Ticket | Reviewable delivery | Evidence boundary |
| --- | --- | --- |
| #28 | [Caller-limit repair #276](https://github.com/Avistian/r0/pull/276), [19-decision acceptance map and census #279](https://github.com/Avistian/r0/pull/279) | 204 sampled tasks across 17 families, 34 retained weak controls and 17 expected resource refusals. Seven standalone network families and structural families are included. |
| #29 | [402-cell tree portfolio #278](https://github.com/Avistian/r0/pull/278), [direct-forest inspection #281](https://github.com/Avistian/r0/pull/281), [final 63-row/T29-01–08 ledger #283](https://github.com/Avistian/r0/pull/283) | Independent arithmetic, saved replay, structural/diversity/failure denominators, and the retained 90-cell backend matrix. |
| #30 | [Context-only quality #277](https://github.com/Avistian/r0/pull/277), [context-only TabICL retries #280](https://github.com/Avistian/r0/pull/280), [ordered inspection #282](https://github.com/Avistian/r0/pull/282), [request-bound inspection #285](https://github.com/Avistian/r0/pull/285), [GPU #284](https://github.com/Avistian/r0/pull/284) and [operational acceptance #287](https://github.com/Avistian/r0/pull/287) | Selection cannot use episode query labels under the new policies; source-law legacy records remain diagnostic and replayable. |

The detailed ledgers retain source anchors and distinguish source-backed laws,
explicit r0 adaptations, unsupported combinations and source-UNKNOWN choices.
The 723 inventory rows are requirements/options, not 723 generators or a numerical
percentage of paper reproduction. Downstream foundation-model benefit belongs to
#33/#36. These generator checks do not establish superiority to Mitra.

## Using the generators

Start with [the runnable diverse-dataset/training walkthrough](https://github.com/Avistian/r0/blob/9d2e23c5fbff455544a2f2f6cc86d0bdd93f6d48/docs/diverse-datasets-training.md)
and [the campaign guide](generation-campaign-guide.md) for explicit family,
task, shape, observation and difficulty strata. Saved and online generation share
requests and deterministic identities. Use [the online guide](https://github.com/Avistian/r0/blob/a2485a6ed22ba7482da1e78ff3c521a3cb99e506/docs/generation-online.md)
and [coverage stream guide](https://github.com/Avistian/r0/blob/a2485a6ed22ba7482da1e78ff3c521a3cb99e506/docs/generation-online-coverage.md) for training loops and
consistent model/optimizer/cursor checkpoints.

For quality-selected training, follow
[context-only source quality](https://github.com/Avistian/r0/blob/a2485a6ed22ba7482da1e78ff3c521a3cb99e506/docs/context-only-source-quality.md). Check
`item.training_eligible` **before** a model update. Legacy source-law selection can
read query labels and is preserved for diagnosis, not training consumption.
Explicit skips advance the cursor without increasing the trained count.

Use structural checks plus the shared
[context-only learning-curve probe](https://github.com/Avistian/r0/blob/d759b3f1d0d4cd817054458fd1de71d7d1cbfd5a/docs/generation-learning-curves.md) and
[generator usefulness protocol](https://github.com/Avistian/r0/blob/c3d764aa814a1625f2b6652c9b3b52057ed00470/docs/generator-usefulness-final-check.md) to screen
for collapsed, trivial or poorly learnable tasks. Retain weak tasks, duplicates,
refusals and all proposal denominators in diagnostics. A probe score is relative
to the named learner/protocol; it is not evidence that a foundation model will
benefit. Scale only after inspecting the chosen family mixture and measuring its
actual generation cost.

## Verification status

The generator implementation is complete in the published PRs. Review/merge and
actual hosted Colab/Drive durability remain separate gates; the issues are not
administratively closed.

Final combined runtime: `8a3e2dd114662bf31a560b1a2f583c5f4b79c5e7`, clean at
verification. The [identity record](research/ticket-closure/integration-identity.json)
binds every runtime PR head and the source tree. The local review checkout is
`/tmp/r0-ticket-closure-review`; its integration branch is not published as a giant PR.
One overlap was resolved by retaining the caller-bounded causal decoder rather than
the earlier unbounded extraction; 79 scoped decoder/intervention/postprocess checks
passed after that join.

**Default `make check`: 3,995 passed, one skipped, two deliberately deselected.**
[The full log](research/ticket-closure/make-check-pass.log) and
[three-clock receipt](research/ticket-closure/timing-receipt.json) record 259.00s
wall, 256.83s raw-monotonic and 282.38s monotonic elapsed: all under five minutes.
Static checks are included. Other coordinated heavy jobs were paused. The earlier
expanded selection passed all 3,997 tests but one clock exceeded five minutes;
[PR #286](https://github.com/Avistian/r0/pull/286) moves two additional saved-comparison
roundtrips to exhaustive-only. Their assertions and complete CI selection remain
unchanged; no generator regression was removed. A fast pass is not an exhaustive
acceptance claim. The older exhaustive 8,792-pass/1-skip result at `03c2c74` remains
historical and is not substituted for this changed runtime.

Independent public context-selection execution passed 15 cases after retaining
its initial assertion failure. Two fresh context-v2 native-vector quality tasks
inside a categorical mixture matched saved/online output, remained training-eligible
and resumed with zero new attempts; no model update was performed. All 18 original
per-task network archives from the rejected inspection preflight now pass the
request-bound inspector at the final runtime, with unchanged hashes, row values,
targets and identities. Original failures remain retained in the
[replay receipt](research/ticket-closure/original-network-receipt.json).

The smoke targets were attempted after `make check`; `r0 train` and
`r0 eval` commands are not implemented in this checkout (T7/T12). Their retained
[status](research/ticket-closure/smoke-status.json) is NOT_AVAILABLE, not a fabricated
training loss or evaluation table.

[The operational packet #287](https://github.com/Avistian/r0/pull/287) includes
12 successful CPU size/concurrency cells (48 deliveries), up to 8,192 rows × 64
features and workers 1/2, with exact cross-worker identities, phase clocks,
archive bytes and process RSS. Sustained 100M production and downstream benefit
remain unqualified; the finite benchmark does not guarantee their economics.

Actual Modal GPU qualification passed 22/22 declared cases on a Tesla T4. The
packet retains the initial startup failure and the corrected successful app,
source/environment identity, logs, archives and replay checks. Actual billed cost
is UNKNOWN until provider accounting is available. Hosted Colab/Drive reset
persistence is still NOT_RUN; local and Modal replay do not establish it.
