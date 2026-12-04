# Generator delivery review index: issues 28, 29 and 30

This index separates proposed implementation, finite correctness evidence and
scientific usefulness. The changes are published as dependency-stacked review
units. They are not authorization to merge the stack or launch training.

## Start here

| Review question | Entry point |
| --- | --- |
| How do I sample diverse tasks, save them and connect an online training loop? | [Usage guide and runnable walkthrough, #214](https://github.com/Avistian/r0/pull/214) |
| Which paper/specification options have components and evidence? | [723-record semantic ledger, #221](https://github.com/Avistian/r0/pull/221) |
| How do we test whether tasks are learnable and nontrivial? | [Fixed usefulness protocol, #186](https://github.com/Avistian/r0/pull/186), [calibrated controls, #228](https://github.com/Avistian/r0/pull/228), [fresh candidate screen, #233](https://github.com/Avistian/r0/pull/233) |
| How do I run checks quickly without discarding exhaustive coverage? | [Fast default and explicit exhaustive suite, #156](https://github.com/Avistian/r0/pull/156), [token guard before expensive checks, #241](https://github.com/Avistian/r0/pull/241) |
| Was the original conflict repaired? | [#137](https://github.com/Avistian/r0/pull/137) was merged into its feature base; that is distinct from delivery to main. |

## Recent review units

| Behavior | Review units |
| --- | --- |
| Whole same-family intervention draws, frozen custody and fresh delivery | [#255](https://github.com/Avistian/r0/pull/255) |
| PFN fixed/Gamma GP laws and numerical underflow accounting | [#249](https://github.com/Avistian/r0/pull/249) |
| P1/M2 categorical boundaries and feature selection | [#252](https://github.com/Avistian/r0/pull/252) |
| Explicit 60K-row carriers and actual-population tree fits | [#245](https://github.com/Avistian/r0/pull/245) |
| Per-table Dirichlet catalog choices and declared Kumo cluster profiles | [#246](https://github.com/Avistian/r0/pull/246), [#254](https://github.com/Avistian/r0/pull/254) |
| Frozen converted decoding, source-quality decisions and bounded retries | [#250](https://github.com/Avistian/r0/pull/250) → [#251](https://github.com/Avistian/r0/pull/251) → [#253](https://github.com/Avistian/r0/pull/253) |
| P1 equal-mixture, readout/edit and channel/calibration numerical witnesses | [#247](https://github.com/Avistian/r0/pull/247), [#248](https://github.com/Avistian/r0/pull/248), [#256](https://github.com/Avistian/r0/pull/256) |
| Self-contained thread bounds and modular fast checks | [#257](https://github.com/Avistian/r0/pull/257) |
| Typed argmax emission and uniform-stream contract | [#258](https://github.com/Avistian/r0/pull/258), [#260](https://github.com/Avistian/r0/pull/260) |
| Fresh quality retries, terminal feature projection and frozen native custody | [#261](https://github.com/Avistian/r0/pull/261), [#262](https://github.com/Avistian/r0/pull/262), [#269](https://github.com/Avistian/r0/pull/269) |
| Dirichlet activation catalogs and positive-domain log measurement | [#263](https://github.com/Avistian/r0/pull/263), [#265](https://github.com/Avistian/r0/pull/265) |
| Graph/network joins, finite A1/LimiX witnesses and M1 mixture assembly | [#264](https://github.com/Avistian/r0/pull/264), [#266](https://github.com/Avistian/r0/pull/266), [#267](https://github.com/Avistian/r0/pull/267) |
| Source-generation extraction preserving public patch points | [#268](https://github.com/Avistian/r0/pull/268) |

These are recent additions, not the complete inventory. Follow each PR's base and
stated source/adaptation boundaries; correctness evidence has the finite scope
recorded there.

## What the numerical evidence means

Actual-task packets exercise public saved and online delivery, archive replay,
source identities and zero-work resume. Independent scalar equations, covariance
calculations and primitive custody checks test semantics separately from a second
call to the same generator. Finite packets cover the stated configurations and
seeds; they do not prove every valid combination or complete paper reproduction.

The fresh difficulty screen retained all 540 declared task IDs: 527 reported and
13 resource refusals. Its authored candidate portion contains 504 tasks across
42 cells. Eighteen cells demonstrated nontriviality under the declared small
learner protocol; 16 were learnable without demonstrated excess difficulty and
eight were unresolved. The 36 source-shaped reference attempts had 13 cap
refusals, leaving all three reference cells incomplete. These are exploratory
results, not training benefits or a production mixture recommendation.

Use the source-quality filters only as explicit policies. Keep every attempt,
rejection, exhaustion and resource refusal. A weak but valid task is not silently
a generator defect. A diagnostic budget refusal is not evidence that a task is
unlearnable. Do not select a production distribution solely because it defeats a
small baseline: noise can also do that.

## Integration and verification

Frozen integration head: `dffdeba4736dae6c726df916072349031287f77a` in
`/tmp/r0-combined-review`, branch `review/combined-generator-delivery`.

The default `make check` passed in **238.30 seconds total wall time** (3m58s),
including formatting, lint, types, boundaries and other static checks:
**3,897 passed, one skipped**, pytest 188.16 seconds. Outer thread environment
variables were unset; the Makefile supplies its own bounds. The measurement ran
without other coordinated heavy jobs. See the [complete passing log](research/generator-delivery-final/make-check-pass.log).
The first attempt caught embedded Python formatting in the guide; its
[failure log](research/generator-delivery-final/make-check-format-failure.log) is
retained and PR #214 contains the fix. No tests ran during that failed attempt.

The exhaustive `make check-all TEST_JOBS=8` passed in **1,248.39 seconds total
wall time** (20m48s): **8,753 passed, one skipped**. Its verifier accounted for all
8,754 collected cases exactly once across eight successful shards. See the
[complete aggregate log](research/generator-delivery-final/make-check-all-pass.log)
and [shard receipt summary](research/generator-delivery-final/exhaustive-receipt.json).
Full raw node-ID receipts remain in the recorded local directory and are bound by
SHA256; bounded shard logs are published beside the summary.

Independent execution on the exact
frozen head passed 59 focused intervention, environment and quality-lifecycle
tests, plus literal typed-emission checks and exact frozen replay for eight actual
populations. See the [independent receipt](research/generator-delivery-final/frozen-integration-receipt.json).
The [source review](research/generator-delivery-final/independent-integration-source-review.md)
checked integration joins and fast-manifest completeness; it is distinct from
execution and does not establish full source-law or Cartesian coverage.
Branch-local checks are retained in each PR. Concurrent branch runs are not the
under-five-minute acceptance measurement.

Review dependency bases before merging. The local integration branch is only a
verification workspace and is not published as a replacement giant PR. The user
checkout and its uncommitted changes remain separate.

The [immutable inventory](research/generator-delivery-final/integration-identity.json)
records all 122 PRs numbered 137 or later visible at verification freeze. Five
inventory pages distinguish ancestor heads, patch-equivalent heads and the
historical promoted stack. PR #137 was merged into its historical feature base;
PR #158 delivers its Gamma laws and reviewed conflict resolution. Unlike the 13
other promotion pairs, no whole-patch identity is claimed for #137. PR #259 is an external proposal and was not integrated
or verified here. The inventory intentionally precedes publication of this index.
Main remained `b9a78206ef6ba77abc3021655e6f68da39795b67` at freeze.

## Limits and remaining evidence

- The ledger has 654 scoped implemented/verified records, 33 implemented but
  unverified, 14 source-undisclosed and 22 outside scope. Zero known missing
  primitives does not establish full source-prior reproduction or whole-ticket
  scientific acceptance. Whole-requirement acceptance remains PENDING.
- Fresh native-vector construction and categorical-source nesting remain
  unsupported quality lifecycles; fixed native-vector recipes are admitted by v1.
  Backend exceptions abort rather than redraw. Accepted observed v3 tasks omit
  posterior probabilities, whose general recomputation is not implemented.
- Source-undisclosed laws stay named as undisclosed. Explicit r0 adaptations do
  not become exact source reproductions because the component tests pass.
- Supported fixed recipes, independently fresh construction, and source-specific
  mixture assembly are separate capabilities. Check each public constructor's
  admission boundary before planning a campaign.
- The usage guide supplies a training-loop integration pattern. The repository's
  train/eval commands have not landed, so model training, train smoke and eval
  smoke remain NOT_RUN. Hosted Colab/GPU acceptance is not established by local
  notebook or CPU checks.
- Beating MITRA or TabPFN remains NOT_MEASURED. That requires held-out real-task
  evaluation with comparable training budgets, seeds and ablations. Generator
  coverage counts and successful archives cannot establish that result.
- No paid execution, cloud launch, production-scale campaign or merge is part of
  this delivery.
