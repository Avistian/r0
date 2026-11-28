# Retained campaign notebook validation

Historical evidence for the [current generation guide](generation-campaign-guide.md).
The newest profile checks are recorded in that guide. Earlier results retain
their original source and execution boundaries.

## Validation status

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

