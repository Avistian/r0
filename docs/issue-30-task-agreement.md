# Finite observed-task agreement

`generation.task_agreement_report` is a bounded offline audit of supplied tasks.
It neither fits nor generates tasks, consumes random draws, or feeds query labels
into selection/adaptation. This adds the observed-target diagnostic portion of
issue #30; it does not establish latent mechanism diversity or downstream benefit.

Pairs require declared feature schemas (legacy empty schemas are ineligible),
identical task type, class vocabulary, feature schema, input and
target shapes/dtypes, context/query row order, missing masks, and observed inputs.
Every failed compatibility condition is retained; reason counts can exceed the
number of ineligible pairs. Task IDs and provenance do not establish row alignment.
Equal observed inputs and explicit row order are the conservative eligibility
contract. Identical duplicate rows cannot establish unobserved entity identity.

For eligible regression pairs, Pearson correlation uses query labels only and
rescales before centering to avoid overflow. Constant targets and fewer than two
query rows are undefined. Classification reports an exact disagreement numerator
and query-row denominator, never Pearson correlation of arbitrary category codes.
Empty classification queries are undefined. All report denominators are explicit;
zero eligible pairs is a valid report, not evidence of diversity.

The caller chooses a finite pilot. Task and conservative numeric-workspace caps
fail before numeric copies; there is no truncation. Caller-owned tensors/provenance,
Python report overhead and process RSS are excluded from that numeric estimate.
The quadratic pair report is additionally bounded by the maximum of 1024 tasks.
Inputs must not change during the call. This report is not a campaign snapshot.

## Reviewer evidence outside tests

Run `python scripts/run_check.py python scripts/task_agreement_walkthrough.py`.
The retained [JSON](examples/task-agreement/report.json) includes literal labels:
`[-3,-1,1,3]` and its negative have correlation -1; two constant-target pairs are
undefined; `[0,0,1,1]` versus `[0,1,1,1]` disagrees on one of four labels. A shifted
input fixture has zero eligible pairs. No source distribution is claimed.

Development retained a missing-API RED, then seven alignment RED failures, then
six classification/short-query/index-validation RED failures. An initial fixture
mistakenly used eight rows despite the linear recipe's 16-row minimum; it was
corrected before interpreting implementation results. Focused acceptance and
static checks do not replace exhaustive CI, scale, hosted, GPU or downstream runs.
Those operational/scientific qualifications remain NOT_RUN/NOT_MEASURED.
