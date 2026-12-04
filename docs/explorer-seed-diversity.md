# Compare datasets across seeds

Open **Compare datasets across seeds**, then **Load training request**. When the
selected generator uses a training request, this copies that exact request.
Otherwise it loads the repository's tiny example mixture. Expand **Campaign
request and limits** to inspect or replace the RunRequest/coverage-plan JSON,
enter one to four comma-separated seeds, and choose one task position.

**Generate seed comparison** calls the same training generation action for every
seed. It creates separate saved tasks and keeps the explorer's active dataset
unchanged. Defaults are two seeds, CPU execution, ten guarded seconds and 64 MiB
of archive budget per seed. The time limit governs each generation worker, not
the entire campaign's parent-side loading and diagnostics. Seeds stay exact
63-bit decimal strings in the browser; the downloadable JSON preserves original
integer request values.

Every requested outcome appears, including failures and constant, missing or
weak examples. No extra acceptance threshold, filtering or retry policy is
introduced; any policy already declared inside the request still applies.
Failures retain their error and actual worker attempt files when those files
exist. Missing resource fields remain unavailable. A failed campaign with no
successful task still has a report and both failure rows.

The summary separates three kinds of evidence:

- **Structure:** explicit causal parent adjacency, node counts and parent-edge
  counts, with named wrapper paths. Signatures exclude numeric function
  parameters. Unsupported structures are unavailable; different recipe hashes
  or episode IDs are not counted as structural diversity.
- **Function:** the existing fixed context-only constant, linear and stump
  probes. They use at most 32 context rows and 32 features, with preprocessing
  fitted inside the probe. Regression loss is squared error divided by training
  variance plus squared error; classification loss is error rate. Query labels
  are not read by these probes. These are diagnostics, not foundation-model
  training outcomes or a hard-enough criterion.
- **Realization and resources:** actual shape, class count, final missing cells,
  constant/empty context features, effective request, saved archive and worker
  receipt. These describe what happened rather than requested distributions.

No tiny seed set proves broad coverage. Constant feature counts do not measure
all saturation effects, and adjacency signatures do not measure functional
similarity. Valid extremes remain saved for inspection.

**Download exact seed comparison JSON** includes the original request, explicit
addresses, effective requests, all outcomes and artifact paths. The same report
is written below `seed-campaigns/<campaign-id>/report.json`; per-case records and
generation attempt receipts remain alongside it. Reopen an individual archive
using the explorer's saved-data controls. Repeat an effective RunRequest through
the existing generation/training interfaces for deterministic task replay;
wall time and fresh campaign paths naturally differ.

See the [explorer guide](explorer-guide.md) for normal sampling and training-loop
usage, and [local evidence](evidence/issue-126-seed-diversity/README.md).
