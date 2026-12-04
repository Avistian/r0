# Generator gap follow-up

Historical follow-up at `03c2c74`. The subsequent
[ticket closure delivery](ticket-28-30-delivery.md) reconciles the actual issue scope
and records the later selection, inspection, GPU and acceptance work. Optional
general posterior capabilities below are not additional ticket-completion gates.

This follow-up extends the December 2 delivery. It does not claim that every
paper distribution or every combination of generators has been reproduced.

## Implementation changes

| Previous limitation | Follow-up behavior | Review unit |
| --- | --- | --- |
| Fresh native-vector sources could not enter quality retries | Fresh vector construction now retains learned functions and construction streams through quality assessment, saved/online delivery and replay | [#271](https://github.com/Avistian/r0/pull/271) |
| Whole-function redraws required scalar equations, one target node and no pipelines | Explicit v2 preserves vector equation geometry and frozen pipelines and protects all target nodes; default v1 is unchanged | [#272](https://github.com/Avistian/r0/pull/272) |
| Categorical mixtures could not contain quality-retry components | Outer selector and inner quality evidence now remain bound through accepted, exhausted and aborted outcomes; addressed native/converted/vector sources can satisfy default freshness | [#273](https://github.com/Avistian/r0/pull/273) |
| Observation transforms lacked a usable exact class-law report | Additive inspection reports cover fixed linear and directly observed native-logit laws; missing active inputs, unsupported stages and amplified inverse error are refused | [#274](https://github.com/Avistian/r0/pull/274) |

The categorical composition is specifically **a categorical mixture containing
quality-retry components**. This does not promise arbitrary nesting in both
orders. Its selector and failure records must bind both the outer request and
the selected component.

The probability report is a conditional law given a frozen generating mechanism
and retained observation controls. It is not a Bayesian posterior over unknown
model parameters. Supported cases must reconstruct the required inputs from
observed values; hidden source values are permitted only as refusal checks.
Class probabilities on the task itself keep their existing behavior. General
latent-variable integration and quality-selected v3 probability inspection are
not closed by this follow-up. In particular, ordinary priors inspection still
refuses quality-v3 records whose selected-source custody is owned by generation;
this restriction was tested with an actual generated and saved v3 task.

## Verification

Combined source head: `03c2c74a84506778842373dc7fbc873216fb5d4e`, clean at freeze.
The [immutable identity and four PR heads](research/generator-gap-followup/integration-identity.json)
record the exact integration; every feature head is an ancestor. This integration
branch remains local. The default `make check` passed in **243.06 seconds total
wall time** (4m03s), including static checks: **3,936 passed, one skipped**;
pytest time was 213.65 seconds. Outer thread variables were unset and the
Makefile supplied its bounds. No other coordinated heavy job ran during this
measurement. The [complete log](research/generator-gap-followup/make-check-pass.log)
is retained.

The exhaustive `make check-all TEST_JOBS=8` passed: **8,792 passed, one skipped**,
with all **8,793 collected cases accounted for exactly once** across eight
successful shards. The [aggregate log](research/generator-gap-followup/make-check-all-pass.log)
and [receipt summary](research/generator-gap-followup/exhaustive-receipt.json)
retain the exact results and SHA256 bindings for complete local raw receipts.
The aggregate `/usr/bin/time` reading (1,171.33 seconds) is smaller than the
largest shard's pytest elapsed reading (1,225.21 seconds). Both are retained;
this inconsistent exhaustive timing is not presented as a wall-time benchmark.
It does not replace the separately measured default-suite result. An
[independent reconciliation](research/generator-gap-followup/exhaustive-independent-review.md)
confirmed all receipt/log bindings and counts, while retaining that timing
qualification.

Independent execution in an isolated checkout of that same head passed all
30 public cases for interventions, categorical quality and observed class laws
(no failures or skips). Its 14.22-second pytest timing was contended with the
exhaustive run and is not a benchmark. See the
[receipt](research/generator-gap-followup/independent-execution/receipt.json),
[log](research/generator-gap-followup/independent-execution/pytest.log) and
[JUnit](research/generator-gap-followup/independent-execution/junit.xml).

The [cross-composition report](research/generator-gap-followup/cross-composition-report.json)
checks the interaction between PR #271 and PR #273: default-fresh categorical
selection of a native-vector quality source, two fixed task IDs, distinct
construction stream states, both accepted, exact saved/online agreement and zero
new attempts on resume. The complete request and raw driver are retained beside
that report; there were no rerolls or training updates.

Independent read-only reviews cover the
[integration joins and fast manifests](research/generator-gap-followup/integration-source-review.md)
and [probability-law implementation](research/generator-gap-followup/probability-source-review.md).
They are distinct from execution evidence. Branch-local checks are retained in
the individual PRs. No change has been merged to main and no training/cloud job
has been launched.

## Using the new capabilities

- Native-vector quality: follow the bounded CPU configuration and walkthrough in
  PR #271. Retain refusals and retry histories when building datasets.
- Vector/pipeline interventions: use the existing public sampler or fresh
  construction controls with `version="full-hyperprior-intervention-r0-v2"`.
  Frozen pipeline calibration is retained, not refitted under the replacement.
- Sampling, archives and online-loop acknowledgment remain covered by the
  [existing guide, #214](https://github.com/Avistian/r0/pull/214).
- The [prior delivery index, #270](https://github.com/Avistian/r0/pull/270) records
  the earlier tested head. Results from that head are not substituted for this
  follow-up's combined validation.
