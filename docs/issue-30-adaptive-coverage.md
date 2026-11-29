# Adaptive accepted-coverage candidate

This is an r0 extension for M30-02, not a paper reproduction or evidence that
adaptation improves training. It adjusts the next batch of generation proposals
using accepted counts from completed, sealed synthetic generation rounds. It does
not ingest labels, predictions, model embeddings, protected milestone scores, or
external training-consumption events. It is a coverage candidate; difficulty,
complementarity, and measured-cost feedback policies remain separate work.

`AdaptiveCoveragePolicy` contains a coverage template and positive integer controls
in parts per million: exploration, smoothing, and maximum absolute probability
change. The template's total is the update cadence: all proposals in that round
must have terminal persisted outcomes before an update. Limits bound the number
of updates (1–128) and total proposals (at most 100M), including the initial round.
Every round retains the same stratum definitions and mandatory task minimums.
IDs advance by the entire previous proposal count, including failed tasks.

For each stratum, let `t` be the normalized template weight, `c` its cumulative
accepted count, `C` the total cumulative accepted count, and `B` the next batch
size. Its deficit is `max(t * (C + B) - c, 0)`. Normalize these deficits, mix with
uniform exploration, smooth toward that distribution from the previous one, then
scale the update if its largest absolute change exceeds the step cap. Hierarchical
weights define conditional target shares; the receipt preserves the hierarchy.
Zero target share still receives explicit exploration and any mandatory minimum.

Probabilities live on a deterministic lattice of `10^12 * number_of_strata` units.
Exact rational largest-remainder rounding bounds arithmetic size while preserving
the configured exploration floor, total probability one, and step caps. Ties use
sorted stratum keys. Reserve minimum counts first, then allocate residual tasks
by largest remainder using those probabilities. These are quota-allocation
probabilities, not independent categorical draws per task. Realized task shares
can differ because of mandatory minima and integer rounding. Every probability
vector, including the initial vector, is retained in the state.

## Worked update

Start with two equally weighted families, ten proposals per round, and one
mandatory proposal each. Exploration is 20%, smoothing 50%, and the maximum
absolute change is 10 percentage points. The initial quotas are five and five.
Suppose all five A proposals fail and all five B proposals are committed. This is
an explicit arithmetic fixture, not a measured generator failure rate.

Cumulative accepted counts are `(0, 5)`, and the next horizon is 15. Deficits are
`(7.5, 2.5)`, normalized to `(0.75, 0.25)`. Exploration gives `(0.7, 0.3)`;
smoothing gives `(0.6, 0.4)`. This meets the change cap. Reserving one task each
and allocating the eight residual tasks gives next-round quotas `(6, 4)`.
Reducing the step cap to five percentage points instead yields probabilities
`(0.55, 0.45)`. Failures remain in the previous round; adaptation does not retry
those IDs, erase rejection reasons, or assert that failure-prone families are
scientifically valuable. A persistently failing family can attract more proposals;
the caps bound this behavior, and the history makes it reviewable.

## Save, resume, and authenticate

The public API is in `r0.modules.generation`:

- `replay_adaptive_coverage(policy)` constructs the initial state.
- `run_adaptive_shard(state, index, out)` executes a guarded shard and binds the
  full policy state to `adaptive-coverage.json`. Repeat to resume before sealing.
- `load_adaptive_coverage(path)` checks complete arithmetic replay on reload.
- `inspect_adaptive_coverage(state, out)` reports coverage and probability history.
- `advance_adaptive_coverage(state, out)` seals terminal output and derives the
  next state. Run the next state in a new directory. Repeating an update against
  the same unchanged sealed output is deterministic.
- `verify_adaptive_feedback(state, prior_directories)` rechecks all feedback
  against the original sealed source directories in round order.

Keep the state files and every round directory. An update is never inferred from
an interrupted run. Pending, admitted-without-outcome, incomplete-archive, or
actively written outputs cannot be sealed. A seal prevents subsequent writes;
resume pending work before advancing. At the configured final round, seal output
with `seal_coverage` without requesting another update.

Feedback records contain the preceding plan identity, sealed content-tree hash,
and per-stratum committed/terminal-failure counts. JSON replay verifies the
arithmetic but cannot authenticate missing source files. A fabricated internally
consistent count receipt can replay; `verify_adaptive_feedback` detects its
mismatch against retained source output. The feedback hash is provenance, not an
input to selection arithmetic. Dataset values are never feedback features.

The policy does not silently filter valid weak or rare tasks. Accepted counts mean
archive integrity and request binding, not numerical replay, learnability,
mechanism diversity, actual training consumption, or downstream benefit. The
latter two remain NOT_MEASURED. Notebook controls and other adaptive signal families remain outstanding; this
component does not close all of #30.

## Command-line rounds

`configs/generation/adaptive-coverage-example.json` declares a tiny two-family
policy: four proposals per round, two shards, and at most two updates (12 total
proposals). Its JSON contains exactly `version: adaptive-request-v1` and `policy`.
The policy declares the template and all five controls explicitly; there are no
implicit omitted policy choices. Request reads are bounded to 16 MiB.

```bash
r0 plan-adaptive --config configs/generation/adaptive-coverage-example.json --out state-0.json
r0 generate-adaptive --config state-0.json --out round-0 --shard 0
r0 generate-adaptive --config state-0.json --out round-0 --shard 1
r0 inspect-adaptive --config state-0.json --out round-0
r0 advance-adaptive --config state-0.json --source round-0 --out state-1.json
r0 generate-adaptive --config state-1.json --out round-1 --shard 0
r0 generate-adaptive --config state-1.json --out round-1 --shard 1
```

Resume unfinished shards by repeating their generate command **before** advancing.
`advance-adaptive` checks terminal outcomes, seals the old round, and atomically
writes the next state under a destination lock. Keep state files outside source
round directories. The command rejects overwriting the predecessor or writing
inside the sealed source tree. It does not start the next round automatically.

If execution stops after sealing but before publishing the next file, repeat the
same advance command with the same old state, source directory, and destination.
The retained seal makes that recovery deterministic. Repeating a successful
advance preserves the same next state. A different policy or successor is not
silently overwritten. Keep the old state and round directories for provenance
verification. `--source` is specific to advancing; `--shard` is specific to sharded
generation. `--quiet` suppresses successful output and retains errors.

The corresponding public file APIs are `write_adaptive_coverage(config, out)` and
`write_next_adaptive_coverage(config, source, out)`. The CLI does not verify all
historical source directories on every generation call; use
`verify_adaptive_feedback` when authenticating the full retained history.
