# Reconstructed I2 timing and replay

The [original comparison](../README.md) measured a 4.243 s median across
80 CPU attempts. The target is ≤0.75 s for the same reconstructed source.
The separate revised-split profile uses a pinned upstream generator.

## Shared-host result

**Speed HOLD.** The [paired summary](shared.json) and
[per-address timings](shared.csv) were recorded under concurrent CPU
load. Both workers produced the same 55 successful tables and the same
22 non-timeout failures. The 60 s deadline expired on addresses 3, 102
and 147 for each worker. The completed tables matched the original
source, recipe, mechanism and array archive digests. The 22 other
failures comprise eight raw record limits, thirteen graph resource
limits and one nonfinite evaluation. No replacement was attempted.

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| Attempts | 80 | 80 |
| Median generation wall time, all attempts | 5.172 s | 4.082 s |
| Median generation wall time, successes | 7.306 s | 5.480 s |
| Median complete-attempt CPU time, all attempts | 5.108 s | 3.748 s |
| Successes within 0.75 s | 1 | 2 |
| Peak worker RSS (KiB) | 1,060,284 | 990,944 |

On the 55 matched successes, 54 ran faster by wall time and 55 took
less process CPU time. The median candidate-to-baseline ratio was
0.747 for generation wall time and 0.733 for complete-attempt CPU time.
Pair starts differed by at most 16 ms. Concurrent work and machine
conditions make the absolute times specific to this run.

## Lower-load repeats

The same snapshots ran on the same addresses twice more. The first
repeat overlapped three evaluation workers after generation finished.
The second ran without other project jobs. The two benchmark processes
still ran together. Times below include all 80 attempts per arm.

| Load | Baseline median | Candidate median | Matched successes | Candidate faster | Different deadline outcomes |
| --- | ---: | ---: | ---: | ---: | --- |
| [Evaluation only](quiet.json) | 3.908 s | 2.856 s | 56 | 56 | [Address 3](quiet.csv) |
| [No other project jobs](isolated.json) | 3.209 s | 2.253 s | 57 | 57 | [Address 102](isolated.csv) |

For the second repeat the baseline generated 57 tables and the candidate
58. Each had the original 22 non-timeout failures. Address 102 reached
the baseline deadline and took 48.68 s on the candidate. Its equivalence
remains unverified. On address 3, which differed in the first repeat,
both snapshots completed in the second and the digests matched.
All observations of each completed address across the three trials
agreed on source, recipe, mechanism and array hashes.

The second repeat reduced the all-attempt median by 29.8%. Its candidate
median is still three times the 0.75 s target. Only seven successful
draws finished within that budget. **Speed HOLD** across all three loads.
The repeats share addresses and are separate timing observations.

## Method

The [comparison command](../../../../scripts/mixture366/compare_i2_replay.py)
runs two local Python processes. One loads the baseline and one loads the
candidate. Both call `TrainingMixture("reference", seed=366).proposal(i).raw()`
through the existing [producer](../../../../scripts/mixture366/produce.py).
For every address they start together and wait for both results before
starting the next pair. Each has one Torch thread and the same 60 s wall
deadline. The fixed addresses are 0, 3, …, 237. All are regression tasks
with 1,024 rows, context 614 and widths 8, 16, 32 or 64.

- The wall gate includes every attempt. On success the producer stops
  the clock after generation, ordering and shape validation, before
  hashing and saving. The complete-attempt wall and process CPU timings
  also include writing the producer receipts and arrays. Both exclude
  waiting for the other worker.
- The paired ratios divide candidate time by baseline time on addresses
  that both workers generated. Timeouts remain in both outcome ledgers.
  A timeout on only one side cannot establish equivalence for that pair.
- The comparison checks the full proposal and either the exact error or
  the source identity and SHA-256 digests of the recipe, mechanism and
  array archive. The archive covers ordered features, targets, feature
  kinds and probabilities. Per-row signatures exclude timing, start and
  memory measurements. The complete local pair ledger includes them.
  Expect its digest to change with the machine and load.
- These timings measure raw generation. They exclude later quality
  filtering and model training. They do not measure accelerator supply.

## Reproduce

Use the repository Python environment and an unused local output directory.
This experiment requires no upstream checkout or real data.

```bash
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
base=$(mktemp -d)
git archive bbb92dd5 src | tar -xf - -C "$base"
python scripts/mixture366/compare_i2_replay.py "$base/src" src "$base/replay"
cat "$base/replay/summary.json"
```

## Validation work

The profile keeps the immutable cost memo for one synchronous draw. The
accounting still charges each occurrence, including shared rows. Rectangular
arrays qualify for bulk accounting only after verifying their dimensions,
container types, cell types, depth and all remaining budgets. Ineligible
inputs follow the scalar path. The decoder reconstructs fresh dictionaries
and may retain immutable tuples of builtin floats. There is no cached
acceptance, sampling or custody verdict.

A small [public draw](../../../../tests/generation/test_i2_mixture_cost.py)
at address 21 with 128 rows and context 80 exercised three custody validations
and four materialized graph decodes before and after the change. The
measurements below count calls on that fixture. They are separate from
the wall-time gate.

| Work on the fixture | Baseline | Candidate |
| --- | ---: | ---: |
| Immutable record visits | 153,329 | 28,661 |
| Raw metadata visits | 88,393 | 67,063 |
| Scalar finite-number checks | 45,000 | 19,650 |
| Row equality dispatches | 13,919 | 9,437 |

The operator archive `r0-366-i2-86481963.zip` retains all three pair ledgers,
CSV files and summaries. The shared run is named `paired6` in the archive.
SHA-256 is `8648196303612a7691c67873541af3dafbb23bfb62adc68b4a9a48c15d2189f5`.
