# Generator supply and A100 readiness for #367

**Hold full training.** The generators supplied the measured learner with
room to spare at the three maximum sizes. The learner missed the 30% model
FLOP utilization (MFU) floor, including on resident synthetic data. A faster
learner would also expose a CPU bottleneck for the many short tables in the
proposed 50M-table schedule.

## Three different measurements

All rows use a single A100 80 GB. The first three rows share one timed
run. Variable heights and widths use separate trials. The 25k and 60k
stages exclude Equal-weight even when the sampled height is below 4k.
The 10k measurements elsewhere in this directory are diagnostics.

| Interval | Tables | Tables/s | Input wait | Useful BF16 MFU | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| A · 4,096 × 512 | 400 | 1.689 | 0.030% | 8.46% | [Live](gate-live.csv) |
| B · 25,000 × 512 | 78 | 0.215 | 0.037% | 8.51% | [Live](gate-live.csv) |
| C · 60,000 × 512 | 30 | 0.083 | 0.085% | 11.32% | [Live](gate-live.csv) |
| A · variable, C128 | 12,000 | 110.72 | 0.046% | 8.49% | [Two windows](linked-summary.csv) |
| B · variable | 2,400 | 8.04 | 0.21% | 16.47% | [long25](variable.csv) |
| C · variable | 1,200 | 2.76 | 0.18% | 24.55% | [long60](variable.csv) |

1. [Step 0f](qualification.md) measured **9.40%** MFU in 120.94 seconds
   with resident synthetic inputs. Real full-width training for 962.34
   seconds reached **9.56%** with **0.053%** exposed wait. The live peaks
   were 67.24–68.34 GiB. Eliminating the 0.515 seconds of wait could add
   only about 0.005 percentage points. Existing attention kernels alone
   exceeded the time budget for a 30% result at 4,096 × 512.
2. [Paced full-width delivery](step0f.md) makes real inputs and transfers
   them to the GPU, with a timer representing the learner. All three
   stages passed the strictly below 5% wait target at a 50% consumption
   rate. These trials test supply. They earn no measured MFU.
3. [Variable tables](windows.md) cost much less per example. A 30% learner
   at the measured Stage A mix would need roughly 425 tables/s. With 61
   generation workers and three other cores, the existing service cost
   needs to fall by a factor above 2.2 even with perfect balancing.
   [The cost breakdown](resources.md) includes every rejected attempt.

## Read the evidence in order

| Question | Record |
| --- | --- |
| What did the first measurement cover? | [Historical timing](historical.md), [definitions](method.md), [mechanism profiles](mechanisms.csv) |
| Did the optimized generator preserve its distribution? | [Matched controls and refusals](parity-checks.md) |
| Which Equal-weight families admit tasks at full width? | [48-family census](families.md), [individual results](equal.csv) |
| How did we measure the GPU and choose its microbatches? | [Initial live runs](a100.md), [batch harness](step0f.md), [combined check](qualification.md) |
| Why does a cheaper task distribution change the answer? | [Shape law](choices.md), [height sensitivity](height.md), [missing values](observation.md), [signal](signal.md) |
| How do we keep the intended binary mix? | [Long-stage quotas](balance.md), [support screen](robustness.md), [producer costs](screen-supply.md) |
| Can a longer queue cover worker jitter? | [Worker timing](later.md), [queue simulation](queues.md), [storage and delivery](staging.md), [disjoint draws](draws.md) |
| Which weights are included? | [Two specialists and shared control](architecture.md) |
| How much would all three stages cost? | [Current decision](decision.md), [model assumptions](schedule-cost.md), [earlier plans](window-pricing.md) |
| What would halt or resume training? | [Checkpoint and failure tests](stability.md), [verified input order](receipts.md) |
| How can another engineer verify these results? | [Profile commands](reproduction.md), [training and cost commands](reproduce-training.md), [receipt digests](files.csv), [additional digests](files-2.csv) |
| Which findings changed the implementation? | [First review](review-initial.md), [implementation](review-implementation.md), [follow-up](review-final.md) |
| How can I teach this experiment? | [Instructor lab](../issue367/tabicl/course/optimization.md), [offline reader](../issue367/tabicl/teaching.md) |

## Limits on the evidence

On the [paired v7 panels](parity-checks.md), 5,235 attempts yielded
4,887 comparable pairs and 348 matched refusals. The largest observed
per-column KS distance was 1/4,096. Class frequencies and the ExtraTrees
decision matched throughout. The tall control uses an independent
traversal under the same fitted-parameter policy. This is separate
from the change in accepted populations caused by minority quotas and
the optional support screen.

**Equal-weight remains incomplete at family level.** At 4,096 × 512
the production census saw admissions for 46 of 48 families. Exact
analytic GP retained its 1,024-row refusal. A separate local RFF check
admitted only three of 480. The source-level quota alone cannot prove
equal delivery of all families. Every refusal remains observable.

The [cost model](decision.md) covers 50M variable-size tables across
both specialists and all three stages. It includes a 10% reserve.
The candidate using 62 / 56 / 20 physical cores at successive stages
costs **$1,134** at nominal pace, **$1,245** at +10% duration and
**$1,356** at +20%. No full campaign was launched. The final producer
rules, packed queues and host sizes have no end-to-end A100 timing.
The projections do not establish training quality, production
readiness or parity with TabICLv2 or Mitra.
