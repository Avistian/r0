# Historical full-width supply trial

This is the initial paced trial, before the stratified and variable-size runs.
See [the current result](README.md) for the final measurements and open gates. The 64-core producer completed
15 timed demand tests. Its slowest case spent 0.72% of elapsed time beyond
the nominal compute intervals. In the first live run at each of the three
training heights, input and transfers consumed less than 0.35% of the
learner clock. The two 10k shapes are diagnostic points only.

| Rows × 512 | Tables at 50% demand | Target / s | Delivered / s | Total wait | Real updates | Live wait | Live MFU |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 15,200 | 8.421 | 8.399 | 0.273% | 200 | 0.345% | 6.71% |
| 25,000 | 120 | 1.106 | 1.104 | 0.141% | 36 | 0.184% | 6.38% |
| 60,000 | 90 | 0.332 | 0.332 | 0.053% | 12 | 0.277% | 8.35% |

The first four numerical columns come from [the CPU clock](delivery.csv).
The remaining columns come from [the live A100 receipts](accelerator.csv).
These are the initial results before removing unused row queries. Read the
[A100 tests](a100.md) for the faster schedule, updated demand and batch-size
comparison, the [method](method.md) for the implementation and guardrails
and [family results](families.md) for the cost and refusals of each prior.

## What reached the consumer

The 30-minute test took 1,809.84 s after a 4.42 s cold fill. It delivered
14,212 graph and 988 Equal-weight tasks. These counts include 10,108
classification tasks and 5,092 regressions. None of the 15 trials used
prefab examples, a second container or duplicated addresses. All tables
had 512 physical columns. Natural constants remained in the tensor. In
the long run 5,667 tables had all 512 columns varying on the screen's
support, and the median was 507 varying columns.

Across the [15 timed cases](delivery.csv), 38,101 finished attempts produced
17,575 accepted tasks, 20,513 explicit refusals, 12 memory-limit failures and
one timeout. The consumer used 17,128 accepted tasks. The rest were unused
and earned no throughput credit. Pending jobs were recorded separately.
See [all refusal categories](supply-refusals.csv).

The original source-share schedule underrepresented the selected imbalanced
binary tasks. The [stratified schedule](method.md#stronger-sampling-check)
checks each of the 51 inventory cells as well. These are engineering tests at
full width. They establish no new accuracy or mixture-selection result.

## Development record

Every attempt counted against the same gross reservation limit. The earlier
attempts are in [history.csv](history.csv). The first build failed before the
worker ran. A second attempt finished its calculations but egress protection
prevented a large function result from returning. The worker now transmits a
bounded, compressed report on its existing RPC channel and checks the digest.
Neither incomplete run contributes a performance measurement.

| Revision | Mixed tables delivered | Total wait | What this established |
| --- | ---: | ---: | --- |
| `85719b27` | 1,344 / 1,600 | 46.83% | The first implementation missed the rate and deadline. |
| `09b0fe82` | 796 / 800 | 34.80% | Faster fits helped, but the queue could starve at the last source quota. |
| `ed9b259d` | 1,600 / 1,600 | 16.54% | The two staging buffers and extra quota-specific proposals allowed the run to finish. |
| `54f15a17` | 1,600 / 1,600 | 2.69% | Single-thread kernels, less repeated distance work and bounded graph construction cleared the short test. |

All four mixed trials used 50% demand. The code evolved between trials.
They illustrate bottlenecks and the process of fixing them. They cannot isolate
the speed contribution of any one change. In particular, the later runs include
the history and nine-wide response transformations.

## Production profile

The [profile receipt](packets.csv) covers a 64-core CPU-only container with
28 concurrent isolated workers for the main profile. It returned all 1,359
records. Single-thread numerical libraries were checked at both ends.

- [400 mechanism and fit attempts](mechanisms.csv) span 4,096, 10,000,
  10,240, 25,000 and 60,000 rows. Every case has 512 columns. Five attempts
  with the same forced MLP seed refused on a nonfinite first block. The
  remaining 395 completed. At 60,000 rows the median full-DAG wall time
  ranges from 3.24 s for linear to 9.01 s for EM. The largest observed
  child peak in this matrix is about 1,027 MiB.
- [288 Equal-weight attempts](equal.csv) cover 48 families, three target
  types and two addresses each. Of 232 raw tables, 95 passed the entire
  production path. There were 134 unpredictable targets, one affine recode,
  one missing context class and one constant target. The remaining 56
  attempts refused during generation. In this census 47 families emitted
  data and 36 delivered at least one packed table. Exact `analytic/gp`
  refused all six addresses at its documented 1,024-row ceiling.
- [328 scheduled proposals](sources.csv) produced 185 accepted tasks and
  143 refusals. Four separate replays of previously expensive addresses at
  the worker memory ceiling produced two accepted tasks and two explained
  refusals. See [profile-refusals.csv](profile-refusals.csv).
- [339 distribution comparisons](parity.csv) include 180 forced or default
  graph requests and 159 actual scheduled slots. All 306 comparable pairs
  were identical. The baseline and candidate accepted the same 181 through
  the OOB filter. Maximum marginal KS, class gap and p-value difference
  were all zero. Thirty pairs were refused by both versions and the three
  remaining 60k comparisons exceeded the 300 s profile timeout.
- [Local CPU replays](local-replays.csv) of those same addresses found two
  exact matches, including the masked regression task and the typed binary
  task with 384 categorical columns. Both versions refused the third graph
  for nonfinite values on this host. Local replay does not change the three
  original timeout records. The optimized production calls on Modal, timed
  separately from the reference, accepted two and refused one for filter
  overflow.

## Learner handoff

The processor sends normalized values, support labels and separate query
targets. [The direct handoff test](../../../tests/generation/test_graph_supply_handoff.py)
compares both outputs and gradients against the existing public table API
on two-table, 512-column CPU batches. Changing another table leaves the first
table's output unchanged. A full-size example for each head is exercised by
[the standalone CPU check](../../../scripts/graph_supply_audit/handoff.py).
The prepared-input entry point is opt-in. It shares the existing network and
does not change pretraining defaults.
