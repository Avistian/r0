# The control crossed a million tables. What did that establish?

One A100 80 GB container at a time ran two TabICL-like specialists with
live CPU generation. The classifier had 7,344,750 parameters. The regressor
had 7,968,619. They used separate weights, momentum, learning-rate clocks
and loss monitors. The [training protocol](protocol.md) defines the table
identity, stage rules and review gates.

**The pipeline completed. Hold production.** The 4k stage lost a quarter
of active time to inputs. The later stages had fast enough producers but
the learner stayed below the 30% active MFU goal throughout. All three
stages used much less than the desired 65–72 GiB peak allocation.

## Count the inputs two ways

The learner applied 1,000,000 distinct prepared feature matrices at
1,000,000 distinct addresses. A second count checked the accepted records,
the learner journals and both optimizer clocks. There were 763,648
accepted Graph SCM fits, 172,574 additional disjoint draws from those fits
and 63,778 Equal-weight tables. Each eligible fit provided at most four
draws. This establishes input uniqueness within the run. It cannot prove
that all the generating functions were different.

| Stage | Applied tables | Classifier updates | Regressor updates | Refused proposals | Mean rows | Mean predictors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 981,200 | 4,161 | 2,119 | 2,092,209 | 576 | 29.1 |
| B | 16,400 | 198 | 104 | 43,919 | 5,629 | 28.3 |
| C | 2,400 | 56 | 26 | 6,150 | 11,998 | 32.1 |

The labels “4k”, “25k” and “60k” describe ceilings. Only 428 training
tables exceeded 25,000 rows and only 84 exceeded 50,000. Extra forward and
backward passes tested both specialists at exactly 4,096 × 512,
25,000 × 512 and 60,000 × 512. They contributed no optimization steps or
training credit. The [size study](size-study.md) explains why a curriculum
with more long contexts can cost much more at the same table count.

## Separate learning from the context available at evaluation

The common curve scores the same 48 local development datasets with
two splits and 128 queries each, at up to 4,096 labeled rows. Average
the two splits within each dataset. For relative loss, compare with a
constant estimated from the context, then give binary classification,
multiclass classification and regression equal weight. Lower is better.

| Applied tables | Relative loss | Binary AUC | Multiclass AUC | Regression R² |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.518737 | 0.4597 | 0.5101 | −0.0075 |
| 50,000 | 0.794337 | 0.7402 | 0.8749 | 0.2143 |
| 650,000 | 0.523793 | 0.8075 | 0.9522 | 0.7180 |
| 890,000 | 0.514223 | 0.8102 | 0.9508 | 0.7315 |
| 981,200 | 0.513503 | 0.8090 | 0.9514 | 0.7330 |
| 997,600 | 0.513428 | 0.8114 | 0.9515 | 0.7303 |
| 1,000,000 | 0.513862 | 0.8114 | 0.9513 | 0.7305 |

The individual notebooks retain all 36 control readings including step
zero. Across the final two stages at fixed 4k context, 24 of 48 datasets
improved. The change in macro relative loss was +0.000359. Its 95%
paired interval was [−0.001913, +0.002744], from 10,000 resamples of
datasets within task. It spans zero. It gives no estimate of the variation
between independent training seeds.

Hold a column fixed in the next table to see how much the *weights*
changed the answer. Hold a row fixed to see how much the *evaluation
context* changed the answer. The values are relative losses.

| Weights saved after | Up to 4,096 labels | Up to 10,000 labels | Up to 60,000 labels |
| --- | ---: | ---: | ---: |
| A | 0.513503 | 0.508491 | 0.506532 |
| B | 0.513428 | 0.507851 | 0.505877 |
| C | 0.513862 | 0.507914 | 0.505830 |

The exit gate at 60k improved by only 0.000047 from B to C. In contrast,
giving the final weights more context reduced relative loss by 0.008032
from the first column to the last. Only five datasets reached the longest
limit. None were regression tasks. The longest-context evidence is thin.
The 71-table D16 panel and issue #25 stayed sealed.

## Identify what made the learner wait

| Stage | Active tables/s | Input wait | Queue waits over 1 s | Peak GiB | Model MFU | Active MFU | Worker MFU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 142.22 | 25.87% | 607 | 39.82 | 3.67% | 2.72% | 2.28% |
| B | 15.21 | 0.034% | 0 | 39.85 | 9.94% | 9.94% | 5.76% |
| C | 5.01 | 0.020% | 0 | 39.61 | 15.06% | 15.06% | 1.53% |

In A the longest exposed queue delay was 30.59 seconds. Of 1,784.62
seconds of input wait, 1,748.98 came from the queue and 35.65 from
exposed transfer. Faster copies alone cannot close the gap. A generated
table could take many attempts. Refused proposals consumed 74.0% of
the accounted A generation CPU time. The three largest refusal costs were
unpredictable targets (32.04 CPU hours), constant targets (22.13) and
minority frequencies outside the requested rare stratum (15.82).

To estimate a steady-state capacity, multiply accepted tables by the 61
A producers and divide by their summed CPU seconds. That gives 137.19
tables/s. The observed active rate can temporarily exceed that level when
workers fill the queue during startup or saves. The model alone could
process 191.85 tables/s. Sustained input wait below 5% at that rate
requires over 182.26 tables/s, even with ideal overlap.

Even free rejection would only raise this optimistic bound to 527.24
tables/s. This small model at 30% MFU would consume 1,570.31 tables/s
on the same shapes. Faster accepted draws and faster model execution
would both be necessary. The numbers change with model size. Removing
an admission rule would also change the training distribution.

### Follow the attempts for a single slot

A slot asks for one training input. Link its rejected proposals to the
success using the job, microbatch and slot numbers, then verify the slot
appears exactly once among learner inputs. Sum process CPU seconds over
those proposals before computing the following percentiles. Exclude
speculative attempts discarded by the producer. The new
[receipt check](rising/queue_costs.py) also reconciles each subtotal with
the original producer report.

| Requested group in A | Tables | CPU share | Attempts per table | Median CPU s | 99th percentile CPU s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Typed binary, rare | 164,842 | 35.97% | 7.64 | 0.07 | 9.09 |
| Equal-weight | 63,778 | 23.25% | 4.17 | 0.33 | 18.01 |
| Typed binary, remaining | 124,612 | 9.73% | 3.03 | 0.04 | 3.69 |
| Native | 190,942 | 8.41% | 1.99 | 0.11 | 1.05 |
| Typed multiclass | 26,982 | 7.98% | 10.20 | 0.75 | 8.04 |
| History | 191,530 | 6.17% | 1.25 | 0.08 | 0.78 |
| Nine-wide | 191,530 | 6.12% | 1.11 | 0.09 | 0.73 |
| Typed regression | 26,984 | 2.37% | 2.31 | 0.22 | 2.28 |

The two most expensive groups occupied 23.3% of slots and consumed
59.2% of generation CPU time. The median for rare binary slots hides
the expensive tail. One slot needed 253 refusals before success.
Dropping those slots to improve throughput would change the experiment.

Even nominally similar workers varied. Consider the seven A jobs that
each delivered 120,000 tables. Four hosts reported AVX2 through PyTorch.
Their pooled throughput was 130.71 tables/s with 31.57% input wait.
Three reported AVX512 and pooled 160.56 tables/s with 18.80% wait.
Mean predictor cells per table were 16,431 and 16,674 respectively.
This is an association. Neither hosts nor shapes were assigned to
isolate the effect of the instruction set.

In C most of the worker clock went to waiting for the local exit review.
Distinguish model time from active time including input waits, and the
whole worker lifetime including synchronous review. Keep those clocks
separate when [projecting a larger run](../../../scripts/rehearsal/price_run.py).

## Read the evidence

The control clock is defined by training revision
`b7af6d5761446f949dcd78ffa650a414dcd46f54` at its final checkpoint.
The final two-head evaluation state had fingerprint
`ff8e08a21d39799c747e6886d77eda552da8202b4b9bfd73a696cc83b19f9cb2`.
The private export was reloaded and matched to the common development
curve. The [loss diagnostic](learning.md) explains extreme targets and the
[learning-rate lesson](learning-rate.md) explains the table clocks. Use
the [rising protocol](rising/protocol.md) for the later changes.
