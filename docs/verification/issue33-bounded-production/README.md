# Bounded production profile verification

The user approved a separately versioned production law after the original
96-task CPU calibration failed. This is a declared distribution change, not an
exact-output optimization. See [the law](../../issue33-bounded-activation-law.md)
and [CPU-only runbook](../../issue33-cpu-calibration.md).

## Retained failures

The user-run original CPU calibration failed in exponential evaluation; its
saved traceback is `hosted-failure.log`. No A100 phase was requested. The hosted
trace does not identify a task index. Local reproduction independently found the
same error at task 27, seed 33, 4,096 rows × 64 features (`original-failure.json`).
`original-activation.json`, `stage-growth.json` and `range-proof.json` retain the
argument growth and Decimal range calculation: final normalized values exceed
float64 range. Merely rearranging the original expression cannot repair it.

With the new activation law, that exact schedule index passes with finite
inputs, targets and scores (`bounded-original-failure-task-pass.json`). The first
full preparation attempt then accepted and wrote 35 tasks before task 35 failed
the unchanged aggregate admission limit (`bounded-first-attempt-failure.json`).
The diagnostic `bounded-admission-diagnosis.json` records 540,166 parameters and
9,664,888,044 required working bytes against an 8 GiB allowance. This is a genuine
budget exceedance, not evidence that the validator is wrong. The revised bounded
profile explicitly reserves 16 GiB per I2 producer; the original profile retains
8 GiB. Dataset sizes, seeds, graph sampling and schedule membership are retained.

## Scope

These CPU checks do not measure A100 utilization, simultaneous production and
training, learning quality, required startup datasets or sustained disk storage.
The local host differs from Modal. A fresh CPU-only hosted packet is still needed
before sizing and launching a sustained GPU qualification. Neither failure is
removed by a later passing run. No cloud API was invoked for these local checks.

## Full finite schedule

`full96.json` records a fresh preparation of all 96 datasets: 24 each from
analytic/linear, graph/lin, graph/motif and graph/source-i2, seed 33, 4,096 × 64.
All 96 generated, wrote archives and reloaded with matching requests. Total
archive/metadata size is 614,214,679 bytes (about 586 MiB). Preparation took
369.25 seconds on the local host while repository checks ran concurrently.
These timings are descriptive, not isolated optimization or A100 measurements.

| Family | Datasets | Mean generation seconds/table |
| --- | ---: | ---: |
| analytic/linear | 24 | 0.0092 |
| graph/lin | 24 | 0.8025 |
| graph/motif | 24 | 3.4113 |
| graph/source-i2 | 24 | 6.0949 |

Generation intervals exclude serialization and final archive reload; preparation
includes both. This is the selected four-family cohort, not an all-family census.
The size is not a GPU buffer recommendation. The pilot regeneration of task 27
is separate from the 96-task preparation time and retained as a targeted check.

## Repository verification

`make check` passed: 4,654 tests passed, one skipped, six deselected. Static
checks passed; the three warnings concern existing NumPy shape mutation probes
and a scikit-learn class-count fixture. See `check.txt`.

`make smoke` passed with 211 updates and exact recovery. After 100 controlled
steps, regression loss changed 0.204896 → 0.007793, binary 1.011965 → 0.000049709,
and multiclass 1.799790 → 0.000078436 (`smoke.json`, `losses.json`). These controlled
fixtures do not establish learning quality for the new production distribution.
`make eval-smoke` was attempted and exited 2: the CLI has no `eval` command.
No evaluation table is available (`eval-smoke.txt`).

The CI failure at the preceding head was a `/proc` disappearance race after
successful worker cleanup. Reads now narrowly handle missing/reaped processes;
permission errors still propagate. Tests retain descendant termination assertions
and cover the same race in production RSS accounting. Hosted CI must separately
run against the published head; local checks are not a hosted CI result.

The subsequent CPU stages also passed (`cpu-stages.json`): full inventory audit,
compact export, actual learner dimensions and preparation/verification of eight
rolling startup tasks. The source fingerprint remained unchanged throughout.
Rolling startup is not simultaneous generation/training or a buffer-size result.

For reproduction, create the candidate with the CPU runbook's configuration
command. Locally run `prepared_training.py prepare`, `audit`, `compact` and
`rolling-prepare`, plus `modal_a100_qualification/check_inventory.py`, using the
same configuration and fresh output directories. These commands do not call a
cloud API; omit the runbook's launch command for a local-only check. The retained
local preparation used the same public APIs with an explicit uncommitted-source
fingerprint; all CPU-stage receipts shared that exact source and learner identity.
