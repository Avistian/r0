# Context-only adaptive generator candidates

The new `adaptive-synthetic-signals-v2` path combines explicit synthetic coverage,
fixed-probe difficulty, fixed-probe complementarity and measured generation cost.
It is an r0 investigation candidate. It does not measure training consumption,
family synergy, transfer performance or downstream benefit. Those remain
`NOT_MEASURED` and require the authorized #36 training comparison.

The original `adaptive-coverage-deficit-v1` replay format is unchanged. Its legacy
`sealed-synthetic-accepted-coverage` label means **committed artifacts** in that
implementation. Committed artifacts can include source-exhausted candidates and
recipes with unassessed source acceptance. V2 requires an explicit coverage basis:
`committed` or `source_accepted`; unknown acceptance never becomes source acceptance.

## Run a small local pilot and retain its decision

```python
from pathlib import Path
from r0.modules.generation.lib.adaptive_coverage import AdaptiveCoveragePolicy
from r0.modules.generation.lib.adaptive_signals import (
    AdaptiveSignalPolicy,
    replay_adaptive_signals,
    advance_adaptive_signals,
    adaptive_signals_from_json,
    verify_adaptive_signals,
)
from r0.modules.generation.lib.measured_feedback import run_measured_coverage_pilot

# template is a CoveragePlan with independent-source requests, positive minima,
# <=256 candidate IDs, <=16 strata and one shard per nonempty stratum.
policy = AdaptiveSignalPolicy(
    AdaptiveCoveragePolicy(template),
    coverage_basis="source_accepted",
    coverage_weight=1,
    difficulty_weight=1,
    complementarity_weight=1,
    measured_cost=True,
)
state = replay_adaptive_signals(policy)
source = Path("pilot-round-0")
receipt = Path("pilot-round-0-measurement.json")
run_measured_coverage_pilot(state.plan, source, receipt)
state = advance_adaptive_signals(state, source, receipt)
Path("adaptive-state.json").write_text(state.to_json())

restored = adaptive_signals_from_json(Path("adaptive-state.json").read_text())
verify_adaptive_signals(restored, ((source, receipt),))
# restored.plan is the next exact allocation. Generation is an explicit next step.
```

The pilot runner requires fresh paths and CPU requests. It launches one worker
per stratum sequentially, within each request's existing wall-time/storage limits.
It does not resume, retry, download data or launch training. An interrupted pilot
retains its receipt and source directory for inspection; start a new explicit
pilot in new paths. Do not overwrite an interrupted pilot or pass it off as fresh.

The pilot size limit is deliberate: this feedback route inspects small retained
batches. It is not a 100M-dataset campaign benchmark or a guarantee that small-pilot
wall costs extrapolate to long-lived workers. Existing online coverage streams
support large fixed plans separately. Increasing the adaptive batch beyond the
pilot bound requires a separately designed sampling/provenance contract.

## What cost means

The cost basis is
`single-worker-cpu-guarded-coordinator-wall-ns-per-attempted-candidate`.
The monotonic clock surrounds the guarded shard invocation, so the numerator
includes coordinator locking, subprocess startup, generation, validation and
archive IO. Sealing and proxy inspection happen afterwards and are excluded.
This is neither pure generator time nor CPU-seconds. It is hardware/environment
specific; compare only compatible local pilot profiles.

The denominator is every newly attempted candidate in the terminal fresh shard,
including ordinary terminal generation failures. It is reconciled against the raw
worker report and sealed successful/failed source counts. Successful retries
inside a source generator remain one outer candidate; source-attempt counts are
retained separately in task acceptance records. A failure is never counted as a
successful table. Timeouts, interruptions, missing reports and incomplete batches
have unavailable costs; they do not become zero-cost observations. A zero-task
resume cannot produce an adaptive cost measurement.

The receipt retains the full plan, exact shard request identities, raw stdout and
stderr, return status, timing, Python/machine metadata, source-code and
instrumentation hashes, worker environment report and final source-tree seal.
It lives outside the sealed source directory. Changes to either timing receipt or
source artifacts invalidate existing feedback custody. `verify_synthetic_feedback`
recomputes the source-derived probes and compares the complete packet.

These checks **trust the local measurement runner and retained clock receipt**.
Hashes establish association and detect changes relative to saved feedback; they
cannot prove that an arbitrarily supplied elapsed time was truly measured, or
recover a machine's historical timing. Authored `GenerationCostEstimate` values
are still estimates and do not qualify as this measurement basis. Arithmetic-only
state deserialization does not replace source verification.

## Proxy protocol and leakage boundary

`SyntheticProbeProtocol` defaults to the first 128 context rows, at most 32 input
features and 128 encoded features; hard maxima are 512/64/256. Probe-training rows
are alternating context positions starting at zero; the other context positions
are held out. The saved protocol, exact row IDs, predictions and per-row losses
make each result inspectable. This deterministic prefix is a diagnostic sampling
choice, not a claim of a representative random sample.

No query inputs, query labels, latent scores, mechanism values, model outputs,
TabPFN outputs or protected evaluation data enter `probe_context` or its scores.
Source hashes cover complete artifacts for custody; that does not make hidden
values policy signals. Changing query labels leaves scores and selection
probabilities unchanged, although modifying a sealed artifact correctly breaks
its old integrity seal.

Available families are:

- Observational descriptors: context missing fraction, training-half constant
  feature fraction, largest context class share, and regression target variance.
  These are separate descriptors, not a universal hardness score.
- Fixed baseline difficulty: constant baseline; nearest-centroid classification
  or ridge regression; and a single median-threshold decision stump. Numeric
  median imputation and scaling use only probe-training rows. Nominal/binary
  one-hot vocabularies also use only those rows; unseen values map to all zeros,
  with a separate missing indicator. Ordinal/count values retain numerical codes.
  The best mean loss of the linear and stump probes is the difficulty signal.
- Pair complementarity: mean loss of the better whole probe minus the per-row
  oracle union loss. The packet also reports each probe's directional improvement.
  This is a fixed-probe error-complementarity proxy, not demonstrated synergy
  between generating families or a measured benefit for the actual learner.

Classification loss is 0/1 error. Regression per-row loss is squared error divided
by training-target variance plus squared error; variance is floored at `1e-12`.
It is bounded and scale-aware, but it is not a universal cross-task difficulty
metric. The fixed positive ridge penalty is configurable and versioned. Proxy
means are rounded to integer parts per million; stratum scores use the floor of
the mean available task score. Scores of source-exhausted tasks are unavailable.
Unassessed source acceptance stays explicit and does not prevent context probes.
Small contexts, oversized features/encodings, invalid numeric values or solver
failure have named unavailable states. Resource exceptions propagate. No task is
silently removed from the accounting. Reports disclose the available denominator;
a stratum with no eligible scores cannot supply a required proxy channel.

## Exact policy arithmetic

Each enabled signal channel becomes a normalized distribution. Measured all-zero
scores are uninformative and map to a uniform distribution; missing scores are
not zero and reject an update requiring that channel. Coverage deficits use the
explicit cumulative coverage basis and authored target shares. Authored integer
channel weights combine these distributions. Optional measured-cost normalization
divides by wall time per attempted candidate, followed by renormalization.

The existing exact-rational exploration, smoothing, absolute step cap,
probability quantization and minimum-preserving largest-remainder quotas then
apply unchanged. Ties follow canonical stratum keys. Every feedback packet and
probability vector is retained, and round/proposal limits bound history. This is
a finite exact allocation, not a claim of iid paper sampling or policy efficacy.

Independent arithmetic example: difficulty weights 3:1 divided by costs 2:1 give
mass 3:2. Mixing 20% uniform exploration gives 0.58:0.42; smoothing 50% from equal
shares gives 0.54:0.46. At total100 with minimum1 per stratum, the residual98
largest-remainder allocation yields 54 and46 candidates. Costs in this example
are authored fixture values, not measured performance.

Tests additionally retain an actual tiny two-stratum local pilot with archives,
raw timing receipt, recomputed probes and state replay. They check a literal
classification fixture where linear and stump probes each miss two different
held-out context labels: both losses are 0.5 and oracle-union loss is zero.
Neither fixture nor passing tests establish downstream usefulness or 100M
throughput.
