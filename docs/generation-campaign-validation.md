# Retained campaign notebook validation

Historical evidence for the [current generation guide](generation-campaign-guide.md).
The newest profile checks are recorded in that guide. Earlier results retain
their original source and execution boundaries.

## V9 pinned notebook validation

The current notebook pins `e48362731ce5d9fbe26b8511158d30a0e2672ed0` and defaults
to V9: 1,376 cells / 2,752 proposals. All code cells compiled. All nine V1–V9
selectors passed actual notebook plan creation, repeated creation and saved-plan
reload; serialized plans matched the direct API with the same resource limits.
The retained script and receipts are under ignored
`docs/evidence/issue-30-colab-v9-profiles/`.

The portable four-stratum walkthrough saved eight tasks, resumed in fresh
processes with zero new tasks and unchanged archive SHA256 values, reloaded data,
wrote the 100M plan without generation and sealed the completed demo. Run
`scripts/campaign_notebook_walkthrough.py --out /tmp/fresh-campaign-walkthrough`
with the existing compatible environment to reproduce it. Evidence is under
`docs/evidence/issue-30-colab-v9/`.

The actual V9 data cells also generated six tasks in three selected shards:
Xavier gated/uniform binary, Gamma Student-t-center/Laplace-embedding
classification, and typed MLP edge-noise multiclass. Repeating each window
reported zero new tasks and two completed tasks; all three archives retained
their hashes and passed verification/reload. The 100M cell planned the complete
V9 allocation without executing it. This leaves 2,746 original proposals outside
that selected-window check. The plan stays unsealed because those proposals are
pending. Evidence is under `docs/evidence/issue-30-colab-v9-integrated/`.

Each packet records the notebook SHA256 and source identity. Local paths and an
existing CPU environment replace installation and Drive cells. Hosted setup,
Drive persistence and real runtime-reset recovery remain NOT_RUN. These checks
do not qualify 100M capacity, cross-platform bit identity or model-training value.

## V6 pinned notebook checkpoint

This checkpoint pinned `9f7dc933a35a182c38e0e7b5b8fd1c7b824491e4` and defaulted
to V6 (372 cells, 744 proposals). Its four-stratum local walkthrough saved eight
tasks in four archives, reopened the saved plan in a fresh interpreter, resumed
with zero new tasks and unchanged archive SHA256 values, verified/reloaded data,
wrote the 100M plan without generation, and sealed the completed pilot.
Logs remain outside the sealed campaign directory. Source files match the pin.

Reproduce using an existing compatible environment and a fresh evidence directory:

```sh
python scripts/campaign_notebook_walkthrough.py --out /tmp/r0-campaign-walkthrough
```

The script executes the notebook's actual helper/data cells with local paths and
the four-stratum selection. It compiles every code cell but skips installation
and Drive mounting. Evidence is gitignored under
`docs/evidence/issue-30-colab-current-pin/`, including the notebook SHA256 and
archive checksums. This is local fresh-process resume evidence, not a hosted
runtime-reset or Drive-durability test. It does not execute all 744 V6 proposals.

All six V1–V6 selectors also passed actual notebook plan creation, repeated
creation and saved-plan reload with matching identities and expected cell/proposal
counts. Evidence is under `docs/evidence/issue-30-colab-current-profiles/`.

## Historical validation status

The earlier five-data-cell notebook passed locally on the existing Python 3.12.3 CPU
environment: the first four broad-candidate shards committed eight tasks, and
rerunning the window generated zero additional tasks. The remaining 256 pilot
tasks were pending in this notebook check; the complete 264-task portfolio pilot
is separate evidence. The 100M cell wrote a plan only. Current notebook evidence
is ignored under `docs/evidence/issue-30-colab-broad/`.

The earlier four-stratum notebook also passed local checks. A separate process
was killed with SIGKILL after its first
two-task archive committed; resume generated only the two missing tasks and
preserved the original archive SHA256. These are local checks, not hosted proofs.

Local data-cell execution, resume checks and retained pilot artifacts are recorded
under ignored `docs/evidence/issue-30-colab-generation/`. Setup/download and Drive
mount cells are not executed by that local check. Hosted installation, actual
runtime-reset durability, full 100M execution and downstream model benefit remain
NOT_RUN or NOT_MEASURED until direct evidence exists. No full-scale or paid run is
launched by adding this notebook.


The V3 notebook's five ordinary data cells passed locally: it created the
172-cell plan, saved the first eight tasks, reopened them and generated zero new
tasks when the same window was repeated (336 original proposals remain outside
that window). Its 100M cell created a plan without executing it. All three older
selectors created and reopened their plans unchanged. Evidence is ignored under
`docs/evidence/issue-30-colab-mitra/`. This does not cover hosted setup, Drive or
an actual Colab reset. The replacement-cell logic is unchanged from the preceding
validation; its explicit default proposal budget is now 344.


The V4 notebook's five ordinary data cells passed locally: eight tasks saved,
reopened and zero new tasks on repeat, with 384 original proposals outside that
window. Its 100M cell wrote a plan only. All four older selectors created and
reopened unchanged plans. Evidence is ignored under
`docs/evidence/issue-30-colab-direct/`. Hosted setup, Drive and real runtime-reset
recovery remain untested. Replacement-cell logic is unchanged; its explicit
default proposal budget is now 392.

