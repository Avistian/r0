# Evidence for the 15,000-update follow-up

Use the [decision](extended/README.md) for what to keep, the
[plan](extension-plan.md) for what could change the decision and the
[replay](extension-replay.md) for commands. This page separates the
claims that can be checked in the repository from those requiring
private files. All measurements here are for a research screen.

## What reached the A100

The worker source is the Git archive at
`adc40e3fd3d8e81a67329dbe8e4d12c37286a567`. The bookings bind the
code, data and independent label checks. The
continuation recipe also binds the fixed probe. The SHA-256 values
identify each input.

| Object | SHA-256 |
|---|---|
| Source archive | `32fe91cf94c28af603162396f2e452cf8f9230f67c08810cd60bf5478712ed89` |
| Source tree listing | `fb686efe01399f03a85d894b664dfec36741dd409ce0e91596d4aebe07f9faa3` |
| New ranks | `ef28f53bd517062459f1f009036af44dbd78c945f15fc49a7dcdf1bdf8ca8faa` |
| Held-out synthetic label checks | `49cb8652a00446711106bac146a589d31d329ac169bb4c0de9f01ba4d44d6018` |
| Four-height synthetic panel | `f074ea08b420e2751d41689ed5a2ad1df3a62e0932d7820d75b9aed79f66c4c6` |

The [launcher](../../../scripts/architecture35/launch.py) names the
source files explicitly. The [data audit](extension-data.md) covers
10,000 replacements from the frozen #367 recipe, candidate refusals,
the 51 quota checks, two seed schedules and input uniqueness.
The temporary synthetic cache used 42 parts. The local development
tables, their predictions and their monitoring
results stayed off the workers. D16 and #25 were never opened for this experiment.

### Where a restart is valid

A continuation starts with its own 10k weights and a new optimizer.
A restart *within* that continuation must restore the optimizer and
random state as well. Swapping the two would change the experiment.

Three clients stopped while preparing the uploads for B 36701 and
both C1 seeds. Each had initialized an application but had neither
created a training call nor returned a checkpoint. The interrupted
bookings remain visible as `NO_RESULT` in the
[ledger projection](extended/attempts.csv). I checked the logs and
call records before submitting those three cells again with the same
source, parent states and survey. All three used
separate booking IDs and directories. No failed training was silently
replaced with another seed or starting state.

## What the public files prove

| Claim | What to inspect | What still requires private inputs |
|---|---|---|
| Opening predictions match | [10k errors](medium/errors-10000.csv), [opening errors](extended/errors-0.csv), [digests](extended/continuity.json) | Re-encode every opening query with the original metadata and compare the earlier query file. |
| Final model uses labels | [Accelerator](extended/confirmation.json) and [CPU](extended/cpu-confirmation.json) intervention summaries | Load each actual checkpoint and repeat the intervention on the same tensors. |
| Recovery covers the right steps | [Retained states](extended/recoveries.csv) and [worker records](extended/attempts.csv) | Reload the weights, counts, learning rate, optimizer and CPU random state. Check CUDA random-state presence and the synthetic history. |
| All reviews happened | [Local fast checks](extended/fast-15000.json), [synthetic history and costs](extended/changes.json) | Repeat predictions, reconstruct split membership and authenticate the original files. |
| Repeated training views are excluded | [Draw](extended/draw.json) and [receipts](extended/draw-receipts.json) | Rebuild and compare the underlying feature arrays. |
| Promotion follows the rule | [Anonymous errors](extended/errors-5000.csv), [intervals](extended/decision.json) and [10k comparison](extended/changes.json) | Recompute errors from targets and logits. |
| Training speed is consistent with the estimated workload | [Seed 36701](extended/intervals-36701.csv), [seed 36702](extended/intervals-36702.csv) and [worker totals](extended/training.csv) | Reconstruct the widths of all four views in every update and the GPU event trace. |

The initial implementation reviews, including the rejected draft,
remain in the [review record](continuation-review.md). The public
replay checks consistency. A checksum by itself cannot verify what
ran on an accelerator.

## Continuity and collapse checks

All three layouts and both seeds completed a single 5,000-update
continuation. No second training segment was needed. We downloaded
all six sets of events and weights, recomputed the file digests,
replayed the 18 retained recovery states and released the temporary
input volume. At 13k, 14k and 15k the A and B optimizers each had
500 checked momentum buffers per run and C1 had 502. They were finite
FP32 tensors with the corresponding parameter shapes and scheduled
learning rates. The saved probe histories contained four, five and
six measurements. The CPU random state loaded. The GPU random state
was checked for structure and presence. Recovery was never needed in
this block, so we make no claim of bitwise GPU replay after interruption.

The comparison uses each model's 10k, 12.5k and 15k predictions.
The private [opening check](../../../scripts/architecture35/continuity.py)
reconstructs the metadata of the previous release before hashing. An
additional comparison of the decoded dataset records found exact
equality of all 245,022 opening predictions (40,837 queries for each
of six models), class ordering and score rows. The metadata and
learning rate schedule changed between blocks. The opening predictions
did not.

The 96 independent synthetic problems comprise 32 of each task.
For each checkpoint, preserve the features and shuffle only the
association with labeled context targets. A second comparator predicts
a constant from those labels. The following numbers use the FP32 CPU
checks. A positive gap means lower error with the correct pairing.
Each row reports the range over the six final models or the worst
observed discrepancy.

| Task | True-label error | Smallest gap to shuffled | Smallest gap to constant | Largest absolute GPU to CPU error difference |
|---|---:|---:|---:|---:|
| Binary | 0.19350–0.19857 | 0.25168 | 0.25351 | 0.0001253 |
| Multiclass | 0.42820–0.43484 | 0.28488 | 0.27831 | 0.0001201 |
| Regression | 0.37432–0.39457 | 0.61820 | 0.61306 | 0.0003202 |

All six models passed both precision checks. This is a label-use
test. It does not show that a model understands the underlying causal
mechanism or that it transfers to a particular real application.
The [original failed run](analysis.md) remains visible.

### Can feature repeats explain the intervention?

Of 24,576 synthetic monitor queries, 3,458 matched a context
feature vector after preparation. In three tables every query
matched. The [new measurements](extended/unseen.json) score the
unmatched queries on the remaining 93 tables. A stricter sensitivity
test uses only the 74 tables with no match at all. The gaps below
are the *smallest* increases in mean error found among the six models.
The two minima need not come from the same model.

| Task | Tables with no matches | Shuffled minus correct | Constant minus correct |
|---|---:|---:|---:|
| Binary | 23 | +0.21550 | +0.21231 |
| Multiclass | 24 | +0.26320 | +0.25615 |
| Regression | 27 | +0.58912 | +0.58015 |

Thus the intervention survives exclusion of every table with an
exact repeat. Related examples can still share generating mechanisms.
Use the [overlap analysis](overlap.md) for what the equality check
does and does not detect.

### Independent arithmetic on the saved predictions

A [second implementation](score_audit.py) reads the same authenticated
development queries, class order and targets. It uses scalar arithmetic
for the Brier score and RMSE. For ROC AUC, each positive earns one
point per negative it outranks and half a point for a tie. For average
precision, evaluate the increment in recall at each distinct score
times the precision after admitting the whole tied group.

The audit matched 735,066 predictions across 864 dataset evaluations
(three checkpoints, six runs, 48 datasets). This counts the workload,
including repeated queries across models. There are only 40,837 query
positions. The largest absolute error difference was 1.46 × 10⁻¹¹
in the original target units. Every score passed a check with absolute
and relative tolerances of 10⁻¹². The minority calculations covered
288 dataset evaluations. The maximum absolute difference in AUC was
1.11 × 10⁻¹⁶ and the context cutoff reproduced both mean recall and
false positive rate exactly at 12.5k and 15k. This checks the arithmetic
using the original data parser and predictions. It would miss a defect
shared by that parser or the original input construction.

Use the [private replay inputs](extension-replay.md#rebuild-the-private-synthetic-inputs)
and run the command locally. It prints aggregate counts and numerical
differences only.

```bash
python "$V/score_audit.py" --tables "$TABLES" --eval "$EXT/eval"
```

## Monitoring without selecting a checkpoint

The six runs each completed the same 256 synthetic checks at the
opening, then every 1,000 updates. That is 9,216 table evaluations
of 256 distinct problems. No task mean fell more than 0.02 below its
opening score. The synthetic review compared task means across four
heights. It did not estimate the accuracy of 512-wide problems.
Only two examples per task have 60,000 total rows in this small
panel. Treat a bucket change there as a prompt to investigate.

The [nine local datasets](monitoring-plan.md) have two fixed splits,
at most 2,048 labeled rows and 128 queries per split. We take the
classification log loss or regression RMSE relative to the constant,
then average equally across the three tasks. Lower is better. The
first three checkpoints were evaluated from saved states. All six
trajectories were clear before training the continuation. At 15k
the fast check ran on the returned weights before comparison.

| Update | Mean relative loss across six | Mean scoring seconds per model | Where to check |
|---:|---:|---:|---|
| 0 | 1.324699 | 92.34 | [Opening](medium/fast-0.json) |
| 5,000 | 0.535154 | 86.64 | [Halfway](medium/fast-5000.json) |
| 10,000 | 0.509649 | 77.80 | [Parent](medium/fast-10000.json) |
| 15,000 | 0.506886 | 63.64 | [Fixed follow-up](extended/fast-15000.json) |

Every model had a lower loss at each observation. The final change
was small, between −0.00582 and −0.00110 within a run. No model
triggered the stop for two consecutive increases. These times depend
on concurrent CPU work. The mean is not a forecast of the latency
of a live GPU-based validation job. Only the separate 48-dataset
development comparison can meet the architecture decision rule.

## Capacity, speed and validation overhead

The [survey](extended/survey.json) used one NVIDIA A100 SXM4 80 GB
and Torch 2.15.0+cu132. For each shape, the time is the arithmetic
mean of classification and regression optimizer times. Memory is the
larger training allocation of the two, in GiB. See the [4k and 10k
records](extended/hardware.csv) and [longer inputs](extended/boundaries.json)
for both inference and training. Each test uses one table with 512
features, random inputs and disposable model weights.

| Total rows | Labeled | A seconds / GiB | B seconds / GiB | C1 seconds / GiB |
|---:|---:|---:|---:|---:|
| 4,096 | 3,072 | 0.568 / 2.50 | 0.581 / 4.08 | 0.464 / 2.47 |
| 10,240 | 7,680 | 1.320 / 5.97 | 1.354 / 9.95 | 1.058 / 5.97 |
| 25,000 | 18,750 | 3.208 / 14.28 | 3.285 / 24.01 | 2.561 / 14.28 |
| 60,000 | 48,000 | 8.253 / 34.28 | 8.431 / 57.51 | 6.706 / 34.28 |

All 24 head, layout and shape combinations completed. Only 10,240
rows enter the memory decision. At 25k and 60k we had one warmup
and one timed update per head. The 60k mean time for C1 is 18.8%
shorter than A. That ratio has no repeatability estimate. The highest
single MFU was 5.41%. The [local full reviews](review-timing.md)
have different context lengths from these measurements.

The live architecture experiment had four successive views per update.
Each view had 1,024 rows. The median width was 26 and the maximum
192. Compare the [recorded training](extended/training.csv) with the
[standalone timing calculation](worker_clocks.py). Medians use the
49 full 100-update windows after update 100 in each run. Pooled MFU
uses all updates, including startup and the dispatch check. Divide
three times the sum of forward FLOPs by total training seconds and
312 trillion BF16 FLOPs per second. Divide 40,000 delivered views
by the two workers' combined time for the last column.

| Layout | Median ms/update 36701 | Median ms/update 36702 | Training seconds | Worker seconds | Pooled MFU | Views per worker second |
|---|---:|---:|---:|---:|---:|---:|
| A | 159.03 | 260.62 | 2,212.00 | 2,411.87 | 0.612% | 16.58 |
| B | 257.87 | 166.34 | 2,237.69 | 2,365.15 | 0.605% | 16.91 |
| C1 | 155.81 | 242.95 | 2,084.38 | 2,211.30 | 0.621% | 18.09 |

Each layout ran once in the 156–166 ms group and once in the
243–261 ms group. Both seed orders appear in each group. Neither
layout nor seed alone explains this difference. The GPU name was
the same across separately scheduled workers. The records cannot
separate host throughput, accelerator load and differences in
batch composition. Recheck on the same worker with counterbalanced
order before attributing a small speed difference to architecture.

There were 36 passes over 256 fixed synthetic tables. They took
146.96 of 6,988.32 combined worker seconds (2.10%). The six individual
fractions ranged from 1.60% to 2.90%. They include the opening pass.
These figures exclude the separate 96-table label interventions from
the numerator. The fast development checks ran on local CPUs after
the worker returned. They caused no paid GPU wait in this test. A
live synchronous session would also have to account for the snapshot,
handoff and evaluation delay. The hoped-for 1–2% total review cost
remains unverified.

**Production remains unqualified.** Even on the screen's ready cache,
the fastest worker processed 22.77 training views per second. At the
screen's modeled worker rate, 50 million deliveries would require
34.11/s on $1,250 or 47.37/s on $900. A future configuration has
different batch packing, context lengths, CPU allocation, feeder
costs, retries and validation overhead. This screen measured neither
a production wait fraction below 5% nor 30% MFU. Its 60,000 distinct
training views cannot establish 50 million distinct learned functions.

## One authorization covers both medium experiments

The 10k run and the additional 5,000 updates shared the same $50
gross cap. The first 13 bookings reserved $24.49300728. The
[ten new bookings](extended/attempts.csv) reserved $18.69319560,
including a survey, six completed training calls and the three
interrupted submissions. Total reservations were **$43.18620288**.
The unused allocation was $6.81379712. The previous studies had
reserved $364.96679448, so gross reservations across the related
studies reached $408.15299736. No further work was launched.

| Work | Worker seconds | Estimated USD | Posted USD |
|---|---:|---:|---:|
| [To 10k](longer-verification.md#cost-of-this-extension) | 12,776.31 | 10.894101 | 10.89583921 |
| New survey | 538.14 | 0.458858 | 0.45897324 |
| A continuation, both seeds | 2,411.87 | 2.056553 | 2.05949161 |
| B continuation, both seeds | 2,365.15 | 2.016717 | 2.01844933 |
| C1 continuation, both seeds | 2,211.30 | 1.885534 | 1.88888284 |
| **Both experiments** | **20,302.77** | **17.311763** | **17.32163623** |

The modeled price for each worker second is $0.00085268 for one
A100 80 GB, four CPU cores and 24 GiB of host memory. This uses
the [screen rates](costs.md#three-different-dollar-amounts) and
measured seconds. The reservation also allows time for startup,
shutdown and overhead. Totals use unrounded inputs. Local evaluation
and local data generation are outside these provider amounts.

The [10k snapshot](medium/posted.json) covers 07:00–09:00 UTC and
the [continuation snapshot](extended/posted.json) covers 12:00–14:00
UTC on 21 December 2026. Together they match all 20 returning
applications in the two [billing reports](https://modal.com/docs/sdk/py/latest/Environment#billingreport).
The continuation alone accounts for $6.42579702. A booking name
can recur between experiments. Match by application identity
within the relevant interval. Neither temporary volume nor any of
the three interrupted submissions had a matching line. Their charge
is unknown. Posted amounts are **NOT_SETTLED** and can change.
The gross guard never spends the difference between reservations
and the current bill.

## Repository and reader verification

I checked the code, frozen results and lesson at `34a08b2e`.
A clean source export with none of the private training inputs,
development tables or model weights passed **198 tests** for the
architecture, validation and course. All three architecture reports,
the checkpoint trajectory and the interval summaries replayed.
Regenerating the paired changes and the full reader gave byte-for-byte
matches. The reader refused to overwrite an existing destination and
rejected a one-byte change to the final error table.

The [reader build](../issue367/tabicl/teaching.md#walk-through-the-training-experiment)
binds 69 architecture inputs. The HTML has SHA-256
`7334c966cf0f6e9277f3333e7c805dfdb6ab55e011152e8f3cb0bf25f2703fd6`.
In offline Chromium the architecture exercises completed 1,978
interactions and 3,986 numerical checks. These included both seeds,
paired omissions, minority cutoffs, validation scenarios and elapsed
times. Seven viewport widths from 320 to 1,280 pixels showed no
page overflow. No external requests or script errors were observed.
The classroom worksheets and guides are separate from the reader.

`make check` passed the static checks and ran 6,753 passing tests,
one skip and six deselections. Then `make smoke` passed the 100-step
overfit check for seed 3201 with zero maximum difference in the
recovery comparison. `make eval-smoke` produced the last two columns.
These tests use the repository's tiny CPU configuration.

| Task | Initial loss | Final loss | Smoke error | Second smoke metric |
|---|---:|---:|---|---|
| Regression | 0.20489564 | 0.00779308 | RMSE 1.6096635 | MAE 1.2452175 |
| Binary | 1.01196468 | 0.00004971 | Brier 0.49116711 | Accuracy 0.75 |
| Multiclass | 1.79978967 | 0.00007844 | Brier 1.9523922 | Accuracy 0 |

The first full-suite attempt found draft copies of two test modules
in a local output directory and stopped during collection. I moved
the drafts outside the checkout and reran all six shards without
changing the test selection. All 11,861 test IDs appeared once in the
six receipts and in the matching JUnit reports. **11,860 passed,
one skipped.** The skip was the CUDA case of
`test_device_is_explicit_and_gpu_agrees_with_cpu` on this CPU-only
host. The paid experiments never ran that separate test.
