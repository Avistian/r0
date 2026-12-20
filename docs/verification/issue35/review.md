# Independent review and disposition

Two independent read-only reviews covered the early implementation through
`28970a52` and the draft audit and ranking commands. The first review
rejected that version. This record preserves the findings and the subsequent
checks. The original reviews predate the final run and do not certify its results.

## Standards

Four protocol findings and five design observations. The most serious
finding allowed an incorrectly labelled checkpoint to reach selection.

| Finding | Disposition |
|---|---|
| The project baseline was absent. | **TabPFN NOT_MEASURED.** Authorization covers the frozen architecture study and keeps TabICLv2 as the only previous measured external reference. No new external weights, external scores or targets entered this comparison. The wider reference evaluation remains open. |
| A caller could put a different network, seed or checkpoint under the expected dictionary key. | [Matching](../../../scripts/architecture35/rank.py) verifies the complete recipe, expected step and fingerprint from the GPU log. The [negative tests](../../../tests/model/test_report35.py) change each field individually. |
| The audit accepted a different width or update budget. | [Submission](../../../scripts/architecture35/launch.py) and [audit](../../../scripts/architecture35/audit.py) now bind the training horizon, width, tree, data and survey. Submission also requires the recorded survey reservation. |
| Preparation lacked direct evidence for the original archive. | [Preparation](../../../scripts/architecture35/frozen.py) checks the source archive, index, tables, two schedules and derived cache. A second build from the pinned ZIP reproduced the rank and manifest bytes. |

The five design changes centralize the episode order, use the shared
batch and row constants, decode recipes in one place, call the task-type
limit `task_floor`, and share [test imports](../../../tests/model/conftest.py).

## Spec

Three partial requirements, three P1 defects, one P2 defect and no scope
additions. The highest severity was P1. The positional error could have
attributed a change in relative feature coordinates to compression.

| Finding | Disposition |
|---|---|
| Archive verification, resource flags and the result analysis were incomplete. | The archive checks above and the [report](../../../scripts/architecture35/report.py) cover the inputs, seed flips, MFU thresholds, latency, memory, costs, residuals, calibration, interval coverage and paired raw-error traces. See [the screen record](README.md) for outputs and limits. |
| C1 shifted feature keys by twelve positions relative to CLS. | [Rotary coordinates](../../../src/r0/modules/model/lib/tabicl_attention.py) preserve the four original CLS and feature key positions. Extra receivers have separate negative positions. A [regression test](../../../tests/model/test_architecture35.py) intercepted the actual SDPA keys, failed on the original code and passed after the repair. The earlier capacity survey is excluded. |
| Checkpoint and horizon checks failed open. | The fixes above predate the qualifying survey. [Public replay](../../../scripts/architecture35/evidence.py) recalculates both seeds, the paired contrasts, intervals and decisions. |
| A recovered run could fail audit solely because an earlier process had failed. | Accept an interrupted prefix only up to the last durable checkpoint when followed by a matching continuation. Require the exact prior state hash, cursor and starting weights. [Tests](../../../tests/model/test_evidence35.py) reject a corrupted state and ambiguous terminal runs. |

A further execution check caught different initial hashes from the same
PyTorch seed across ARM and the training hosts. The initial local scores
were quarantined. [Reconstruction](../../../scripts/architecture35/initial.py)
reproduces the initial state on a CPU using the training image, checks shared
tensors across architectures and requires each GPU opening fingerprint.
The CLI now forwards that state explicitly. This change left the training
source tree and data untouched.
